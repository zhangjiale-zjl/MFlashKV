/*
 * 【文件导览】昇腾（Ascend）读写单个 4KB 块的完整示例主流程
 * - 你现在在：示例应用层（第 2 站）
 * - 上游是谁：read.cc（读盘）和 write.cc（写盘）都会调这里的 run_block_io()
 * - 下一步跳转：
 *     1. mflashkv::ascend::open_link / submit_batches / finish_batches / close_link -> include/mflashkv/ascend.hpp
 *     2. mflashkv::IoBatch / IoRequest / IoStatus -> include/mflashkv/batch.hpp
 *
 * 【读前必看：整体干活分 3 步】
 *   1. run_block_io()：初始化昇腾驱动和 ACLSHMEM，成对拉起 2 个进程（Rank 0 真正干活，Rank 1 只是陪跑凑数），申请 NPU 显存。
 *   2. transfer()：只有 Rank 0 进来——读入 SSD 的连接信息 -> open_link 建隧道 -> 填好取货单拷到 NPU -> submit 下单 -> finish 收货 -> 拷回 CPU 保存文件。
 *   3. 收尾：两个进程碰头同步，释放显存并退出。
 */
#pragma once
#include "mflashkv/ascend.hpp"
#include "shmem.h"
#include <acl/acl.h>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>

namespace {

// 辅助检查函数：本库接口返回 0 表示成功，非 0 表示失败；失败就直接抛异常退出
void check(int rc, const char* action)
{
    if (rc) throw std::runtime_error(std::string(action) + ": " + std::to_string(rc));
}

// 把命令行传进来的块号字符串（比如 "10"）安全地转成无符号整数（第 10 个 4KB 块）
uint64_t parse_block(const char* text)
{
    uint64_t block;
    const char* end = text + std::strlen(text);
    const auto parsed = std::from_chars(text, end, block);
    if (parsed.ec != std::errc{} || parsed.ptr != end)
        throw std::runtime_error("BLOCK must be an unsigned decimal block number");
    return block;
}

// 把一次读写需要交给 NPU 的所有东西，打包塞进同一个结构体（方便一次性拷贝到 NPU 显存）
// 你可以把它想象成一个“快递包裹”：里面既有任务单，也有装数据的 4KB 纸箱和回执单
struct BatchStorage {
    mflashkv::IoBatch batch;      // 总任务单：指向下面的 request、count、result 以及连接对象
    mflashkv::IoRequest request;  // 具体请求：要读/写硬盘的第几个块、数据放哪块显存
    mflashkv::IoStatus result;    // 回执单：NPU 干完活后把“成功/失败原因”写在这里
    uint32_t count;               // 本次要处理的请求数量（本示例固定为 1）
    alignas(64) uint8_t page[mflashkv::kBlockBytes]; // 4KB 数据缓冲区（读盘时收货，写盘时发货）；64 字节对齐是为了贴合硬件缓存行
};

// 【核心函数】真正执行一次 4KB 块读/写的全流程（只有 Rank 0 会进来）
void transfer(mflashkv::Operation operation, char** args, uint64_t block, void* storage,
              BatchStorage* device, aclrtStream stream)
{
    using namespace mflashkv;
    // 第 1 步：读取 SSD 端提前导出的 endpoint 文件
    // 这个二进制文件相当于“仓库门牌号 + 钥匙”，里面记录了 SSD 队列地址、数据槽地址、门铃地址和访问密钥
    mflashkv_urma_endpoint endpoint{};
    if (!std::ifstream(args[0], std::ios::binary).read(reinterpret_cast<char*>(&endpoint), sizeof(endpoint)))
        throw std::runtime_error("cannot read target endpoint");

    // 组装建链参数：告诉底层“本地 CPU 的 URMA 设备名、NPU 物理卡号、NPU 的 EID 地址”
    ascend::LinkOptions options{};
    options.cpu_device = args[1];
    options.physical_device = std::stoul(args[2]);
    options.source_eid = args[3];
    const char* file = args[5]; // 读盘时是输出文件路径，写盘时是输入文件路径

    // 先在 CPU 内存里准备一份空的“快递包裹”，等会填好后整体拷给 NPU 显存里的 device
    BatchStorage host{};
    if (operation == Operation::Write) {
        // 如果是写盘，先把本地文件里整整 4096 字节读进 host.page
        std::ifstream input(file, std::ios::binary);
        if (!input.read(reinterpret_cast<char*>(host.page), sizeof(host.page)) || input.peek() != EOF)
            throw std::runtime_error("input must contain exactly one 4 KiB block");
    }

    // 第 2 步：打通 NPU 到 SSD 的直连隧道（可跳转 src/ascend/link.cc 看内部怎么建链）
    // storage 是外面提前分好的对称显存，借给 link 存放内部状态
    ascend::IoLink link{};
    check(ascend::open_link(options, endpoint, storage, &link), "open link");

    // 第 3 步：填写“取货单”（注意：里面填的指针都是 NPU 显存地址 &device->xxx，因为等会是 NPU 自己看这张单子！）
    host.batch = {link.device, {&device->request, &device->count, 1}, &device->result};
    host.count = 1;                         // 这次只读/写 1 个块
    host.request = {block, device->page, 0}; // 第 block 号块 <-> NPU 显存里的 device->page；第 3 个参数 lkey 昇腾不用，填 0
    // 把填好的单子（以及写盘时的数据）从 CPU 内存拷贝到 NPU 显存
    check(aclrtMemcpy(device, sizeof(host), &host, sizeof(host), ACL_MEMCPY_HOST_TO_DEVICE), "upload batch");

    // 第 4 步：两阶段发起 SSD 读写（这两步都会往 stream 里塞一个 NPU AIV 核函数，可跳转 src/ascend/queue_udma.cpp）
    // 4.1 submit_batches：NPU 自己把 NVMe 命令写给 SSD 并“按门铃”通知 SSD 开工（不阻塞，真实推理里此时可以去干别的计算）
    check(ascend::submit_batches(&device->batch, 1, stream, operation), "submit");
    // 4.2 finish_batches：NPU 盯着 SSD 等它干完，读盘时顺便通过 UDMA 把 4KB 数据拉进 device->page，并填好回执 result
    check(ascend::finish_batches(&device->batch, 1, stream), "finish");
    // CPU 在这里等一下，直到 NPU 流里的 submit 和 finish 全部跑完
    check(aclrtSynchronizeStream(stream), "wait for I/O");

    // 第 5 步：干完活拆掉隧道，把结果从 NPU 显存拷回 CPU 内存检查
    check(ascend::close_link(&link), "close link");
    check(aclrtMemcpy(&host, sizeof(host), device, sizeof(host), ACL_MEMCPY_DEVICE_TO_HOST), "download result");

    // 验货：看 NPU 填的回执单是不是 Success，不是就把错误码打出来
    if (host.result.code != IoCode::Success)
        throw std::runtime_error("I/O failed: code=" + std::to_string(unsigned(host.result.code)) +
                                 " sct=" + std::to_string(host.result.nvme_sct) +
                                 " sc=" + std::to_string(host.result.nvme_sc));
    // 如果是读盘，把已经拉回来的 4096 字节保存成文件
    if (operation == Operation::Read) {
        std::ofstream output(file, std::ios::binary);
        output.write(reinterpret_cast<const char*>(host.page), sizeof(host.page));
        output.close();
        if (!output) throw std::runtime_error("cannot write output block");
    }
}

// 【外层框架】负责把昇腾卡、ACLSHMEM 显存池和双进程同步环境搭起来，再调 transfer()
int run_block_io(mflashkv::Operation operation, int argc, char** argv)
try {
    if (argc != 10) {
        std::fprintf(stderr, "usage: %s RANK DEVICE BOOTSTRAP_URI ENDPOINT CPU_UDMA PHYSICAL_DEVICE NPU_EID BLOCK FILE\n", argv[0]);
        return 2;
    }
    const uint64_t block = parse_block(argv[8]); // 解析要读/写第几个 4KB 块
    int rank = std::stoi(argv[1]);               // 当前进程编号：0 是干活主角，1 是陪跑搭档
    if (rank != 0 && rank != 1) throw std::runtime_error("rank must be 0 or 1");

    // 初始化昇腾 ACL 运行时、选定 NPU 卡、建一条任务流（Stream）
    check(aclInit(nullptr), "initialize ACL");
    check(aclrtSetDevice(std::stoi(argv[2])), "set device");
    aclrtStream stream;
    check(aclrtCreateStream(&stream), "create stream");

    // 初始化 ACLSHMEM（昇腾对称显存库）
    // 【小白必看：为什么不用普通的 aclrtMalloc，而非要用 aclshmem_malloc？】
    // 1. 物理位置都是 NPU 显存（HBM），所以后面仍需用 aclrtMemcpy 在 CPU 和 NPU 之间拷数据；
    // 2. 区别在于“通行证”：普通 aclrtMalloc 分出来的显存，UDMA 搬运引擎不认识，没法直接跨总线读写宿主机内存；
    //    而 aclshmem_malloc 是从这里预留的对称显存池里切出来的，已经提前向 UDMA 硬件登记过访问权限
    //    （一句话：aclshmem_malloc = NPU 显存 + UDMA 通行证，因此昇腾的 IoRequest::lkey 直接填 0，不用像 CUDA 那样手动 register_buffer）；
    // 3. 为什么叫“对称”？因为 ACLSHMEM 要求至少 2 个进程一起初始化，且步调一致地调用 aclshmem_malloc，各自在自己卡上划出同样大小的一块。
    aclshmemx_uniqueid_t id{};
    aclshmemx_init_attr_t attr{};
    attr.my_pe = rank;                 // 我的编号（0 或 1）
    attr.n_pes = 2;                    // 一共 2 个进程
    attr.local_mem_size = 16u << 20;   // 每个进程（每张 NPU 卡）各自预留 16 MiB 对称显存池（demo 用够了；真实大模型放 KV Cache 时可改大到几 GB）
    attr.comm_args = &id;
    if (std::strlen(argv[3]) >= sizeof(attr.ip_port)) throw std::runtime_error("bootstrap URI too long");
    std::strcpy(attr.ip_port, argv[3]); // 两个进程互相找对方的本地 TCP 端口（如 tcp://127.0.0.1:49001）
    attr.option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_UDMA; // 指定底层数据搬运引擎走 UDMA
    check(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr), "initialize ACLSHMEM");

    // 两个进程一起在对称显存池里分出两块 NPU 显存（注意：真实项目只在启动时申请一次、后续反复复用，千万不要每次 IO 都申请释放！）：
    // 1. storage：每条 IoLink 对应 1 份，借给它存放内部连接状态（开 N 条连接就分 N 份）
    // 2. device：存放任务单与 4KB 收货箱（真实项目里通常把“KV Cache 数据页池”和“任务单元数据区”拆开，在启动时一次性规划预分配）
    void* storage = aclshmem_malloc(mflashkv::ascend::link_storage_bytes());
    auto* device = static_cast<BatchStorage*>(aclshmem_malloc(sizeof(BatchStorage)));
    if (!storage || !device) {
        std::fprintf(stderr, "cannot allocate symmetric HBM\n");
        aclshmem_global_exit(1);
        std::_Exit(1);
    }

    // 第一次全体集合：确保 Rank 0 和 Rank 1 都把显存分好了再开干
    aclshmem_barrier_all();
    if (rank == 0) {
        try {
            // 只有 Rank 0 真正执行读/写盘；Rank 1 直接跳过这里，跑到下面的 barrier 等着
            transfer(operation, argv + 4, block, storage, device, stream);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "%s\n", e.what());
            // 注意安全细节：如果中途出错，底层硬件可能还在读写这块显存。
            // 千万别自己 free 显存（容易踩内存崩掉），直接拉着两个进程一起退出最安全。
            // An interrupted transfer may still own the pages. Terminate both
            // ranks without freeing symmetric memory underneath that queue.
            aclshmem_global_exit(1);
            std::_Exit(1);
        }
    }
    // 第二次全体集合：等 Rank 0 干完活，大家一起释放显存、关停环境、体面退场
    aclshmem_barrier_all();
    aclshmem_free(device);
    aclshmem_free(storage);
    check(aclshmem_finalize(), "finalize ACLSHMEM");
    check(aclrtDestroyStream(stream), "destroy stream");
    check(aclFinalize(), "finalize ACL");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}

} // namespace
