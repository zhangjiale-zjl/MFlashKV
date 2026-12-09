/*
 * 【文件导览】NVMe 队列的“记事本”结构体定义（放在 NPU 显存里，专供 AIV 核读写）
 * - 你现在在：NVMe 协议状态数据结构层
 * - 上游是谁：queue_host.cc 负责在建链时初始化它；udma.hpp 把它包进 DeviceLink
 * - 下游是谁：queue_protocol.hpp 里的 submit/finish/publish/retire 全靠这里的字段记住当前发到哪、收到哪了
 */
#pragma once
#include "mflashkv/batch.hpp"
#include "mflashkv/nvme.hpp"

namespace mflashkv::ascend {
constexpr unsigned depth = 256;          // 昇腾后端固定的 NVMe 队列深度：环形队列一共 256 个槽位（每波最多同时发 255 条）
constexpr unsigned page_bytes = kBlockBytes; // 单个块固定 4096 字节
using Request = IoRequest;
using Status = IoStatus;
using Result = IoCode;

// 门铃值的中转小盒子（64 字节对齐，方便 UDMA 单独把它写到远端 SSD 的门铃寄存器里）
struct alignas(64) Doorbell {
    uint32_t value;
};

// 硬盘的“户型图”（建链后固定不变）
struct Geometry {
    uint64_t first_block, block_count; // 这条连接允许访问的起始 4KB 块号和总块数
    uint32_t nsid, qid, lba_bytes;     // 硬盘命名空间 ID、NVMe 队列编号、底层扇区大小（通常 512 或 4096）
    uint64_t slot_dma[depth];          // SSD 宿主机上 256 个 4KB 中转槽的 DMA 物理地址（写进 NVMe 命令让 SSD 知道数据放哪）
};

// 每条连接的私有运行态（存在 NPU 显存里，AIV 核每次发命令和收回执都会更新它）
// 注意：staging、snapshot、doorbell、ordering_word 都是本地显存缓冲区，专门拿来当 UDMA 搬运的源/目标地址。
// Private per-link state. The staging and readback areas are local UDMA operands.
struct Link {
    Geometry geometry;
    // tail：NVMe 提交队列(SQ)写到了第几格（0~255 循环）
    // head：NVMe 完成队列(CQ)读到了第几格（0~255 循环）
    // phase：当前期待的 CQ 翻页标志位（0 或 1，每转满一圈翻转一次，用来区分新旧回执）
    // next_cid：下一条 NVMe 命令的编号（Command ID）
    uint32_t tail, head, phase, next_cid;
    // batch_count：当前整个 IoBatch 一共有多少条请求（超过 255 会分多波发）
    // count：“正在路上还没收回执”的这一波有多少条请求
    // base_cid：这一波第 0 条请求对应的命令编号（用来把回执里的 cid 换算回数组下标 slot）
    // opcode：这一整批是读(kRead)还是写(kWrite)；fault：故障灯（置 1 后后续请求直接拒收）
    uint32_t batch_count, count, base_cid, opcode, fault;

    alignas(64) nvme::Command staging[depth];     // 本地“草稿区”：先把一批 NVMe 命令拼在这里，再用 UDMA 批量写给远端 SQ
    alignas(64) nvme::Completion snapshot[depth]; // 本地“抄录区”：用 UDMA 把远端 CQ 里的回执拉到这里再逐条检查
    Doorbell doorbell;                            // 存放要按响的门铃新值
    alignas(64) uint32_t ordering_word;           // 保序读回用的小格子：按门铃前先从远端 SQ 回读 4 字节，确保命令已落到位
};
int initialize_link(Link& image, const Geometry& geometry, uint16_t first_cid = 0);
} // namespace mflashkv::ascend
