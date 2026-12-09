/*
 * 【文件导览】NPU 核内的 NVMe 协议调度核心（发单、按门铃、收回执、分波次循环）
 * - 你现在在：协议调度层（最精彩的核心逻辑在这里！）
 * - 上游是谁：src/ascend/queue_udma.cpp 里的 AIV 核函数 udma_submit_kernel / udma_finish_kernel 直接调这里的 submit() 和 finish()
 * - 下游是谁：通过模板参数 Transport（实际就是 queue_udma.cpp 里的 UdmaTransfers）把“读写远端队列/门铃/数据页”的活真正发给 UDMA 硬件
 *
 * 【一分钟看懂 4 个函数的分工】
 *   - submit() ：接手一整批请求，先发【第一波】（最多 255 条）给 SSD 就立刻返回，让 NPU 可以先干别的活。
 *   - finish() ：等这一波 SSD 干完（调 retire），如果还有下一波，就继续发下一波（调 publish），循环直到全部搞定。
 *   - publish()：拼装 NVMe 命令 -> （写盘时先搬数据）-> 写入远端 SQ -> 读回保序 -> 按响 SQ 门铃通知 SSD 开工。
 *   - retire() ：不断轮询远端 CQ -> 核对回执 -> （读盘时把 4KB 数据拉回 NPU 显存）-> 按响 CQ 门铃告诉 SSD“回执我收了”。
 */
#pragma once
#include "queue.hpp"

// 既支持在 NPU AIV 核上编译（带上 __aicore__ / __gm__），也方便在 CPU 单元测试里直接跑
#if defined(__CCE_AICORE__)
#define MFLASH_QUEUE_FN __aicore__
#define MFLASH_QUEUE_GM __gm__
#else
#define MFLASH_QUEUE_FN
#define MFLASH_QUEUE_GM
#endif

namespace mflashkv::ascend::protocol {
// 把结果状态码和 NVMe 原始 16 位状态字拆分填进回执单（bit 9..11 是错误大类 sct，bit 1..8 是具体错误码 sc）
MFLASH_QUEUE_FN inline void set_status(MFLASH_QUEUE_GM Status& s, Result code, uint16_t raw = 0) {
    s.code = code;
    s.nvme_sct = (raw >> 9) & 7;
    s.nvme_sc = uint8_t(raw >> 1);
    s.reserved = 0;
}

// 批量把连续 n 条回执单填成同一个状态（比如全部标为 Pending 或 NotCompleted）
MFLASH_QUEUE_FN inline void fill_status(MFLASH_QUEUE_GM Status* s, unsigned n, Result code) {
    for (unsigned i = 0; i < n; ++i)
        set_status(s[i], code);
}

// 【发出一波请求】把最多 255 条请求发给 SSD 并按响门铃；如果搬运通道出错就把连接故障灯 l->fault 亮起来
// Each transfer group returns after local completion. A transport failure faults the link.
template <class Transport>
MFLASH_QUEUE_FN inline bool publish(Transport& xfer, MFLASH_QUEUE_GM Link* l,
                                    MFLASH_QUEUE_GM const Request* r, MFLASH_QUEUE_GM Status* s, unsigned n,
                                    uint8_t op) {
    const unsigned lbas = page_bytes / l->geometry.lba_bytes; // 一个 4KB 块等于多少个硬盘底层扇区(LBA)
    const unsigned tail = l->tail;

    // 1. 在本地草稿区 l->staging 里，逐条拼装标准的 64 字节 NVMe 读/写命令
    for (unsigned i = 0; i < n; ++i) {
        const uint64_t block = r[i].block_id;
        if (block >= l->geometry.block_count) // 块号越界了，直接拒发这一波
            return false;
        // 注意 slot_dma[i]：告诉 SSD“读出来的数据放到宿主机第 i 号中转槽（或者写盘时从第 i 号中转槽取数据）”
        nvme::fill_rw(l->staging[i], op, nvme::advance_cid(l->next_cid, i), l->geometry.nsid,
                      l->geometry.slot_dma[i], l->geometry.first_block + block, lbas);
    }

    // 2. 如果是写盘，得先把 NPU 显存里的数据搬到宿主机对应的中转槽里，SSD 待会才能从那里拿去落盘
    if (op == nvme::kWrite) {
        for (unsigned i = 0; i < n; ++i) {
            if (!xfer.write_page(i, uintptr_t(r[i].address))) {
                l->fault = 1;
                return false;
            }
        }
    }

    // 3. 把拼好的命令写进远端 NVMe 提交队列(SQ)。因为 SQ 是环形队列，如果撞到队尾(256)就要分两段写（后半截绕回下标 0）
    const unsigned first = n < depth - tail ? n : depth - tail;
    l->doorbell.value = nvme::ring_advance(tail, n, depth); // 算出新的队列尾指针，准备按门铃用
    // 关键保序技巧：先写 SQ -> 再从 SQ 回读 4 字节(read_sq_word) -> 最后再按门铃(ring)！
    // 为什么要多此一举回读一次？就像寄快递前先确认包裹已经真放到前台了，再按门铃叫快递员，防止网络乱序导致门铃比命令先到。
    // The SQ readback orders the command and payload before the doorbell.
    if (!xfer.write_sq(tail, l->staging, first) ||
        (n > first && !xfer.write_sq(0, l->staging + first, n - first)) ||
        !xfer.read_sq_word(nvme::ring_advance(tail, n - 1, depth), &l->ordering_word) ||
        !xfer.ring(true, &l->doorbell)) {
        l->fault = 1;
        return false;
    }

    // 4. 更新本地记事本：记住新队尾、这波命令的起始编号和条数，并把这波回执先标成 Pending（在路上）
    l->tail = l->doorbell.value;
    l->base_cid = l->next_cid;
    l->next_cid = nvme::advance_cid(l->next_cid, n);
    l->count = n;
    l->opcode = op;
    fill_status(s, n, Result::Pending);
    return true;
}

// 【回收一波回执】轮询 SSD 完成队列(CQ)，读盘时顺便把 4KB 数据拉回 NPU 显存，最后按响 CQ 门铃
template <class Transport>
MFLASH_QUEUE_FN inline bool retire(Transport& xfer, MFLASH_QUEUE_GM Link* l, MFLASH_QUEUE_GM const Request* r,
                                   MFLASH_QUEUE_GM Status* s, unsigned max_polls) {
    bool nvme_error = false;
    uint32_t seen[(depth + 31) / 32]{}; // 位图账本：记录这一波哪些槽位已经收到过回执，防止 SSD 返回重复回执
    uint16_t pages[depth];              // 暂存本轮刚读好、需要马上用 UDMA 拉回 NPU 显存的槽位号
    unsigned done = 0, stale = 0;

    // 只要还有没收齐的回执，且空等次数没超上限(max_polls)，就一直循环检查
    while (done < l->count && stale < max_polls) {
        // 每次拉取一段连续的 CQ 回执（遇到队列末尾 256 先停一下，保证这一段都属于同一个 phase 翻页周期）
        // Read a contiguous CQ prefix, stopping at wrap so its entries share one phase.
        const unsigned left = l->count - done;
        const unsigned n = left < depth - l->head ? left : depth - l->head;
        if (!xfer.read_cq(l->head, l->snapshot, n))
            break;

        unsigned ready = 0, page_count = 0;
        bool invalid = false;
        for (; ready < n; ++ready) {
            const auto& c = l->snapshot[ready];
            // 检查最低位（翻页标志 phase bit）：如果和我们期待的 l->phase 不一致，说明 SSD 还没写到这一格，跳出等下一轮
            if ((c.status & 1u) != l->phase) {
                ++stale;
                break;
            }
            // 把回执里的命令号 cid 换算回这波里的第几个请求(slot)，并核对队列号、范围和是否重复
            const unsigned slot = nvme::cid_slot(c.cid, l->base_cid);
            const uint32_t bit = 1u << (slot % 32);
            if (c.sq_id != l->geometry.qid || c.sq_head >= depth || slot >= l->count ||
                (seen[slot / 32] & bit)) {
                invalid = true;
                break;
            }
            seen[slot / 32] |= bit;

            if (c.status >> 1) {
                // 高 15 位非 0 说明 SSD 报错了，把具体错误码抄进回执单
                set_status(s[slot], Result::NvmeError, c.status);
                nvme_error = true;
            } else if (l->opcode == nvme::kRead) {
                // 读盘成功！先记下它的槽位号，等出循环后一把用 UDMA 把这几个 4KB 页拉回 NPU 显存
                pages[page_count++] = slot;
            } else {
                // 写盘成功！不需要拉数据，直接盖章 Success
                set_status(s[slot], Result::Success);
            }
        }

        // 读盘关键一步：把上面刚确认读好的 page_count 个 4KB 数据块，从宿主机中转槽批量拉进 NPU 显存！
        if (!xfer.read_pages(r, pages, page_count))
            break;
        // 数据已经真躺进 NPU 显存了，现在才能放心给这些读请求盖章 Success
        for (unsigned i = 0; i < page_count; ++i)
            set_status(s[pages[i]], Result::Success);
        if (invalid)
            break;

        // 推进本地 CQ 读指针；如果刚好走完 256 格绕回 0，就把期待的翻页标志 phase 翻转（0变1，1变0）
        done += ready;
        l->head += ready;
        if (l->head == depth) {
            l->head = 0;
            l->phase ^= 1;
        }
    }

    // 按响完成队列门铃(CQDB)，告诉 SSD：“这些回执我都看完了，格子你可以回收复用啦”
    l->doorbell.value = l->head;
    if (done != l->count || !xfer.ring(false, &l->doorbell)) {
        // 如果没收齐（超时/异常）或者按门铃失败，点亮故障灯，并把所有还停在 Pending 的请求改标为 TransportError
        l->fault = 1;
        for (unsigned i = 0; i < l->count; ++i)
            if (s[i].code == Result::Pending)
                set_status(s[i], Result::TransportError);
    }
    l->count = 0;
    return !nvme_error && !l->fault;
}

// 【第一阶段入口：submit】由 udma_submit_kernel 调用
// 只发第一波（最多 255 条）就返回，剩下的留给 finish() 接着发，方便把“算力计算”和“硬盘读写”重叠起来
template <class Transport>
MFLASH_QUEUE_FN inline void submit(Transport& xfer, MFLASH_QUEUE_GM Link* l, MFLASH_QUEUE_GM const Request* r,
                                   MFLASH_QUEUE_GM Status* s, unsigned n, unsigned capacity, uint8_t op) {
    l->count = 0;
    l->batch_count = n;
    if (!n) // 这次要读写的数量是 0，直接摸鱼返回
        return;
    // 如果连接之前已经故障、或者请求数超出数组容量、或者操作码非法，直接把回执标错并退出
    if (l->fault || n > capacity || (op != nvme::kRead && op != nvme::kWrite)) {
        fill_status(s, n < capacity ? n : capacity, l->fault ? Result::TransportError : Result::NotCompleted);
        return;
    }
    // 算出第一波发多少条（环形队列为了区分空和满，最多同时在途 depth - 1 = 255 条）
    const unsigned wave = nvme::wave_size(n, depth);
    if (!publish(xfer, l, r, s, wave, op))
        fill_status(s, wave, l->fault ? Result::TransportError : Result::NotCompleted);
    // 还没轮到的后续波次，先统一标成 NotCompleted
    fill_status(s + wave, n - wave, Result::NotCompleted);
}

// 【第二阶段入口：finish】由 udma_finish_kernel 调用
// 先把 submit 发出去的第一波收尾，如果总请求数超过 255，就一波接一波地发完、收完，直到全清零
template <class Transport>
MFLASH_QUEUE_FN inline void finish(Transport& xfer, MFLASH_QUEUE_GM Link* l, MFLASH_QUEUE_GM const Request* r,
                                   MFLASH_QUEUE_GM Status* s, unsigned max_polls) {
    unsigned begin = 0;
    while (l->count) {
        const unsigned next = begin + l->count;
        // 收回当前这一波；如果出错了或者所有请求都已收完，就跳出循环
        if (!retire(xfer, l, r + begin, s + begin, max_polls) || next == l->batch_count)
            break;
        // 还有剩余请求，计算下一波大小并继续发给 SSD
        begin = next;
        const unsigned wave = nvme::wave_size(l->batch_count - begin, depth);
        if (!publish(xfer, l, r + begin, s + begin, wave, l->opcode) && l->fault)
            fill_status(s + begin, wave, Result::TransportError);
    }
    l->batch_count = 0;
}
} // namespace mflashkv::ascend::protocol
#undef MFLASH_QUEUE_FN
#undef MFLASH_QUEUE_GM
