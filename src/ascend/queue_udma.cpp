/*
 * 【文件导览】昇腾 NPU AIV 核函数 + UDMA 硬件搬运引擎 + Host 侧启动入口
 * - 你现在在：最贴近硬件的“执行层”（这一份文件同时包含跑在 NPU 上的核函数，和跑在 CPU 上的启动器）
 * - 上游是谁：用户调 ascend::submit_batches / finish_batches -> 先跑到文件最底部的 CPU 启动函数 -> 把核函数发射到 NPU 上执行
 * - 下游是谁：核函数 udma_submit_kernel / udma_finish_kernel 调 queue_protocol.hpp 里的 protocol::submit / finish，
 *             而 protocol 里的每一次远端读写，最终都落到本文件上半部分的 UdmaTransfers 类去直接驱动 UDMA 硬件！
 *
 * 【通俗理解 UdmaTransfers】
 *   你可以把 UdmaTransfers 看成“NPU 里的叉车司机”：
 *   - 写命令(write_sq)、按门铃(ring)、读回执(read_cq)、搬运 4KB 数据页(read_pages / write_page)，
 *     底层全都是一件事：往 UDMA 硬件队列填一张 64 字节的“搬运工单(WQE)”，按一下 UDMA 门铃，然后等叉车干完返回回执(CQE)。
 */
#include "kernel_operator.h"
#include "shmem.h"
#include "gm2gm/engine/shmemi_device_udma.h"
#include "mflashkv/ascend.hpp"
#include "udma.hpp"
#include "queue_protocol.hpp"
#include <cerrno>

namespace mflashkv::ascend {
// 负责在 AIV 核上直接操控一条专属 UDMA 队列的“搬运工”类
// One AIV owns the dedicated HCCP jetty from publication through retirement.
class UdmaTransfers {
    __gm__ UdmaEndpoint& endpoint_;
    static constexpr uint32_t completion = 1u << 5;                    // 标记位：要求 UDMA 搬完这张单子后必须回一张完成回执(CQE)
    static constexpr uint32_t control_flags = 2u | (1u << 3) | completion; // 单条控制类传输（写命令/按门铃/读回执）的标准标志位

    // 填写一张 64 字节（8 个 uint64_t）的 UDMA 硬件搬运工单（WQE）
    // 参数含义：write=写远端还是读远端，region=对端 5 块区域里的哪一块，offset=块内偏移，local=NPU 本地显存地址，bytes=搬多少字节
    __aicore__ void prepare(uint32_t head, bool write, unsigned region, unsigned offset,
                             __gm__ void* local, unsigned bytes, uint32_t flags) {
        auto& q = endpoint_.queue;
        const auto& r = endpoint_.regions[region];
        // 找到 UDMA 提交队列(sq)里第 head 格的位置（每格固定 64 字节）
        auto* wqe = (__gm__ uint64_t*)(q.sq + (head % q.sq_depth) * 64);

        // 按照昇腾 UDMA 硬件手册规定的二进制格式，把操作码（3=远端写，6=远端读）、通道号(tpn)、门禁卡号(tid)、密码(token)、远端地址和本地地址填进去
        const uint32_t dw0 = (flags << 16) | (1u << 28) | (1u << 29);
        const uint32_t dw1 = (write ? 3u : 6u) << 8;
        const uint32_t dw2 = endpoint_.tpn | (1u << 24);
        wqe[0] = uint64_t(dw0) | (uint64_t(dw1) << 32);
        wqe[1] = uint64_t(dw2) | (uint64_t(r.tid) << 32);
        wqe[2] = r.eid[0];             // 对端 EID 低 64 位（建链时已倒序排好）
        wqe[3] = r.eid[1];             // 对端 EID 高 64 位
        wqe[4] = r.token;              // 对端访问密钥
        wqe[5] = r.address + offset;   // 远端（宿主机侧）内存目标地址
        wqe[6] = bytes;                // 搬运字节数
        wqe[7] = (uint64_t)local;      // 本地（NPU 显存）内存地址
    }

    // 把刚才填好的工单提交给 UDMA 硬件（按 UDMA 门铃），并原地轮询等待 UDMA 搬运完成
    // 批量搬多页数据时，只需要最后一张工单要回执；等最后一张成功，说明前面整组都搬完了。
    // Only the last WQE requests a completion. A successful checkpoint retires the group.
    __aicore__ bool submit_and_wait(uint32_t head) {
        auto& q = endpoint_.queue;
        q.head = head;
        dcci_cacheline((GM_ADDR)&q.head);             // 把新队头刷出核内缓存，确保显存里是最新的
        st_dev(head, (__gm__ uint32_t*)q.sqdb, 0);    // 往 UDMA 提交门铃写新值——叫醒 UDMA 硬件开始干活！

        const uint32_t tail = q.tail;
        auto* cqe = (__gm__ volatile uint32_t*)(q.cq + (tail % q.cq_depth) * 64);
        for (unsigned retry = 0; retry < 1000000; ++retry) {
            dcci_cacheline((GM_ADDR)cqe); // 每次读之前先清掉这行缓存，防止读到 AIV 核缓存里的旧值
            const uint32_t word = cqe[0];
            // 检查 UDMA 回执的翻页标志位（bit 2）：还没翻转说明 UDMA 还在搬，继续等
            if (((word >> 2) & 1) == ((tail / q.cq_depth) & 1))
                continue;
            // 高 16 位非 0 说明 UDMA 搬运出错了
            if (word >> 16)
                return false;
            // 搬运成功！推进完成队列指针并按响 UDMA 完成门铃(cqdb)
            q.tail = tail + 1;
            st_dev(q.tail & 0xffffff, (__gm__ uint32_t*)q.cqdb, 0);
            dcci_cacheline((GM_ADDR)&q.tail);
            return true;
        }
        return false; // 等了 100 万次还没动静，判超时失败
    }

    // 封装一次最常见的“单张工单”搬运（填单 -> 刷缓存 -> 提交并等待 -> 若是读操作则清缓存）
    __aicore__ bool transfer(bool write, unsigned region, unsigned offset, __gm__ void* local,
                             unsigned bytes) {
        const uint32_t head = endpoint_.queue.head;
        prepare(head, write, region, offset, local, bytes, control_flags);
        // 为什么要调用 dcci_cachelines？
        // 因为 AIV 核有自己的小缓存，而 UDMA 硬件直接看显存！
        // 发之前先刷缓存，让硬件看到我们刚写的数据/工单；读完后再清缓存，防止核函数读到之前的陈旧缓存。
        // The SDK range includes the cache line containing addr + length.
        dcci_cachelines((GM_ADDR)local, bytes - 1);
        const auto& q = endpoint_.queue;
        dcci_cacheline((GM_ADDR)(q.sq + (head % q.sq_depth) * 64));
        if (!submit_and_wait(head + 1))
            return false;
        if (!write)
            dcci_cachelines((GM_ADDR)local, bytes - 1);
        return true;
    }

  public:
    __aicore__ explicit UdmaTransfers(__gm__ UdmaEndpoint& endpoint) : endpoint_(endpoint) {}

    // 写盘时用：把 NPU 显存里的 1 个 4KB 页搬到宿主机第 slot 号中转槽
    __aicore__ bool write_page(unsigned slot, uintptr_t address) {
        return transfer(true, MFLASHKV_URMA_DATA, slot * page_bytes, (__gm__ void*)address, page_bytes);
    }

    // 读盘时用：把 SSD 刚读好的 n 个 4KB 页，从宿主机中转槽批量拉进 NPU 显存
    __aicore__ bool read_pages(__gm__ const Request* requests, const uint16_t* slots, unsigned n) {
        if (!n)
            return true;
        if (n == 1) // 只有 1 页时直接走单次搬运，开销最小
            return transfer(false, MFLASHKV_URMA_DATA, slots[0] * page_bytes, requests[slots[0]].address,
                            page_bytes);
        // 多页时合并成一组：连续填 n 张工单，只有最后一张(i + 1 == n)要求回执，按一次门铃全部拉回来！
        const uint32_t head = endpoint_.queue.head;
        for (unsigned i = 0; i < n; ++i) {
            const unsigned slot = slots[i];
            prepare(head + i, false, MFLASHKV_URMA_DATA, slot * page_bytes, requests[slot].address,
                    page_bytes, i + 1 == n ? completion : 0);
        }
        // 多页地址可能分散在不同显存块里，直接整块清刷 AIV 缓存最省事安全
        // Clean this AIV's WQEs and destination lines before DMA, then discard
        // cached data after completion. The pages may span separate allocations.
        dcci_entire_cache();
        if (!submit_and_wait(head + n))
            return false;
        dcci_entire_cache();
        return true;
    }

    // 把拼好的 n 条 NVMe 命令写进远端 SSD 的提交队列(SQ)
    __aicore__ bool write_sq(unsigned tail, __gm__ nvme::Command* src, unsigned n) {
        return transfer(true, MFLASHKV_URMA_SQ, tail * sizeof(*src), src, n * sizeof(*src));
    }
    // 从远端 SQ 回读 4 字节（用来在按门铃前做“保序栅栏”，确认命令已经真写到了对端）
    __aicore__ bool read_sq_word(unsigned slot, __gm__ uint32_t* dst) {
        return transfer(false, MFLASHKV_URMA_SQ, slot * sizeof(nvme::Command), dst, sizeof(*dst));
    }
    // 从远端 SSD 的完成队列(CQ)批量拉取 n 条回执到本地 snapshot 数组
    __aicore__ bool read_cq(unsigned head, __gm__ nvme::Completion* dst, unsigned n) {
        return transfer(false, MFLASHKV_URMA_CQ, head * sizeof(*dst), dst, n * sizeof(*dst));
    }
    // 按响远端 SSD 的门铃（sq=true 按提交门铃叫 SSD 开工；sq=false 按完成门铃告诉 SSD 回执已收）
    __aicore__ bool ring(bool sq, __gm__ Doorbell* value) {
        return transfer(true, sq ? MFLASHKV_URMA_SQDB : MFLASHKV_URMA_CQDB, 0, &value->value, 4);
    }
};

// ======================== NPU 侧 AIV 核函数（真正跑在昇腾芯片上的代码） ========================
// [[bisheng::core_ratio(0, 1)]] 表示纯矢量核（0 个 AIC 矩阵核 + 1 个 AIV 矢量核）；
// 每个启动块(GetBlockIdx()) 专门负责 batches[idx] 这一条 IoLink 连接，互不干扰！

// 核函数 1：submit 阶段——读取请求数，发出第一波 NVMe 命令并按门铃
extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void udma_submit_kernel(GM_ADDR batches,
                                                                                       uint8_t op) {
    const auto& b = ((__gm__ const IoBatch*)batches)[AscendC::GetBlockIdx()];
    auto* dev = static_cast<__gm__ DeviceLink*>(b.link);
    UdmaTransfers xfer(dev->endpoint);
    const uint32_t n = *b.requests.count;
    protocol::submit(xfer, &dev->link, b.requests.items, b.results, n, b.requests.capacity, op);
}

// 核函数 2：finish 阶段——等第一波完成，并把剩下所有波次依次发完、收完
extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void udma_finish_kernel(GM_ADDR batches) {
    const auto& b = ((__gm__ const IoBatch*)batches)[AscendC::GetBlockIdx()];
    auto* dev = static_cast<__gm__ DeviceLink*>(b.link);
    UdmaTransfers xfer(dev->endpoint);
    protocol::finish(xfer, &dev->link, b.requests.items, b.results, dev->max_polls);
}

// ======================== CPU Host 侧启动入口（把上面的核函数发到 NPU Stream 里） ========================

// 通过 ACL 接口查找到毕昇编译注册好的核函数符号，并按 blocks（= batch 数量）发射到指定 stream 上
// Use the same registered Bisheng symbol as a kernel launch expression. The
// explicit ACL calls return the lookup and enqueue errors for this invocation.
static int launch(const void* symbol, uint32_t blocks, aclrtStream stream, void** args) {
    aclrtFuncHandle fn;
    if (aclrtGetFuncBySymbol(symbol, &fn) != ACL_SUCCESS)
        return -EIO;
    return aclrtLaunchKernelWithArgsArray(fn, blocks, stream, nullptr, args) == ACL_SUCCESS ? 0 : -EIO;
}

// 【对外接口】启动 submit 阶段（n 个 batch 就启动 n 个 AIV 核并行发各自连接的第一波请求）
int submit_batches(const IoBatch* batches, uint32_t n, aclrtStream stream, Operation op) {
    if (!n)
        return 0;
    if (!batches || (op != Operation::Read && op != Operation::Write))
        return -EINVAL;
    uint8_t opcode = op == Operation::Read ? nvme::kRead : nvme::kWrite;
    void* args[] = {&batches, &opcode};
    return launch(reinterpret_cast<const void*>(udma_submit_kernel), n, stream, args);
}

// 【对外接口】启动 finish 阶段（收齐第一波，并自动跑完后续所有波次）
int finish_batches(const IoBatch* batches, uint32_t n, aclrtStream stream) {
    if (!n)
        return 0;
    if (!batches)
        return -EINVAL;
    void* args[] = {&batches};
    return launch(reinterpret_cast<const void*>(udma_finish_kernel), n, stream, args);
}
} // namespace mflashkv::ascend
