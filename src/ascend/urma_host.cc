/*
 * 【文件导览】解析并校验 SSD 端导出的 endpoint 文件（运行在 CPU 侧）
 * - 你现在在：建链准备层（把二进制“门牌号文件”翻译成 NPU 硬件能直接用的格式）
 * - 上游是谁：src/ascend/link.cc 的 open_link() 会先调这里的 initialize_udma_link()
 * - 下游是谁：调用 queue_host.cc 的 initialize_link() 初始化 NVMe 队列状态
 */
#include "udma.hpp"
#include <ub/umdk/urma/urma_types.h>
#include <ub/urma/udma/udma_abi.h>
#include <cerrno>
#include <cstring>

namespace mflashkv::ascend {
// 把 SSD 目标端导出的原始结构(wire)逐项检查一遍，转换成 NPU 核能直接用的 link + endpoint
int initialize_udma_link(Link& link, UdmaEndpoint& endpoint, const mflashkv_urma_endpoint& wire,
                         uint64_t first, uint64_t count, uint16_t first_cid)
{
    const auto& n = wire.nvme;
    // 第 1 步：核对协议版本与配置（必须版本号一致、队列深度=256、数据槽=256、且目标端中转区在 DRAM 内存里）
    if (wire.abi != MFLASHKV_URMA_ABI || n.abi != MFLASHKV_ABI || n.depth != depth ||
        n.buffer_slots != depth || wire.data_chunks != 1 || n.qid > MFLASHKV_QPS ||
        n.buffer_kind != MFLASHKV_BUFFER_DRAM)
        return -EPROTO;
    // 硬盘扇区大小必须能整除 4096（比如 512 字节或 4096 字节）
    if (!n.lba_bytes || page_bytes % n.lba_bytes)
        return -EINVAL;
    // 算出整块盘一共有多少个 4KB 块，并检查用户请求的区间 [first, first+count) 有没有超出盘的大小
    const auto blocks = n.ns_blocks / (page_bytes / n.lba_bytes);
    if (first >= blocks || count > blocks - first)
        return -ERANGE;

    // 第 2 步：组装硬盘几何信息 Geometry（含 256 个中转槽的物理/DMA 地址，等会填进 NVMe 命令让 SSD 知道数据往哪写）
    Geometry g{};
    g.first_block = first;
    g.block_count = count ? count : blocks - first; // count 为 0 表示把后面剩下的块全包了
    g.nsid = n.nsid;
    g.qid = n.qid;
    g.lba_bytes = n.lba_bytes;
    for (unsigned i = 0; i < depth; ++i) {
        if (!n.data_dma[i] || n.data_dma[i] % page_bytes)
            return -EINVAL;
        g.slot_dma[i] = n.data_dma[i];
    }
    int rc = initialize_link(link, g, first_cid);
    if (rc)
        return rc;

    // 第 3 步：校验并提取对端暴露的 5 块远程内存窗口：
    // [0] SQ（提交队列，256条命令）、[1] CQ（完成队列，256条回执）、[2] SQ门铃(4字节)、[3] CQ门铃(4字节)、[4] DATA（256个4KB中转页）
    constexpr unsigned sizes[] = {depth * sizeof(nvme::Command), depth * sizeof(nvme::Completion),
                                  4, 4, depth * page_bytes};
    endpoint = {};
    for (unsigned i = 0; i <= MFLASHKV_URMA_DATA; ++i) {
        const auto& r = wire.regions[i];
        urma_seg_attr_t attr{};
        attr.value = r.attr;
        // CQ 只需要读权限，另外 4 块区域都需要读写权限
        const unsigned access = i == MFLASHKV_URMA_CQ ? URMA_ACCESS_READ : URMA_ACCESS_READ | URMA_ACCESS_WRITE;
        if (r.bytes != sizes[i] || !r.va || r.len < r.bytes || r.addr < r.va ||
            r.addr - r.va > r.len - r.bytes || r.len > UINT64_MAX - r.va ||
            (r.token_id >> UDMA_TID_SHIFT) > 0xfffff || (r.token_id & ((1u << UDMA_TID_SHIFT) - 1)) ||
            std::memcmp(r.eid, wire.regions[0].eid, sizeof(r.eid)) ||
            attr.bs.access != access || attr.bs.token_policy != URMA_TOKEN_PLAIN_TEXT)
            return -EPROTO;

        auto& out = endpoint.regions[i];
        // 硬件小怪癖：UDMA 搬运指令(WQE)里要求对端 EID 按字节倒序存放，这里提前帮 NPU 反转好，省得核函数每次算
        // UDMA WQEs store the target EID in reverse byte order.
        auto* eid = reinterpret_cast<uint8_t*>(out.eid);
        for (size_t j = 0; j < sizeof(r.eid); ++j)
            eid[j] = r.eid[sizeof(r.eid) - 1 - j];
        out.address = r.addr;                      // 远程内存起始地址
        out.tid = r.token_id >> UDMA_TID_SHIFT;    // 硬件需要的 token_id 字段
        out.token = r.token;                       // 门禁密码
    }
    return 0;
}
} // namespace mflashkv::ascend
