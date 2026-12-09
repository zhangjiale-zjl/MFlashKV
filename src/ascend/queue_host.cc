/*
 * 【文件导览】NVMe 队列状态的初始化与体检（运行在 CPU 侧）
 * - 你现在在：建链准备辅助层
 * - 上游是谁：src/ascend/urma_host.cc 在解析完 SSD 信息后会调用这里的 initialize_link()
 * - 它干了啥：检查硬盘参数合不合法，然后把 Link 状态清零、把初始翻页标志 phase 设为 1
 */
#include "queue.hpp"
#include <cerrno>
#include <limits>

namespace mflashkv::ascend {
int initialize_link(Link& image, const Geometry& g, uint16_t first_cid)
{
    // 参数体检：命令 ID、命名空间 ID、队列号、块数都必须合法，硬盘扇区大小(lba_bytes)必须是 512/1024/2048/4096 之一
    if (first_cid == UINT16_MAX || !g.nsid || !g.qid || g.qid > UINT16_MAX || !g.block_count ||
        (g.lba_bytes != 512 && g.lba_bytes != 1024 && g.lba_bytes != 2048 && g.lba_bytes != 4096))
        return -EINVAL;
    // 防整数溢出检查：确保“起始块号 + 块数”换算成硬盘底层扇区号(LBA)时不会超过 64 位整数上限
    const uint64_t last_block = std::numeric_limits<uint64_t>::max() / (page_bytes / g.lba_bytes);
    if (g.first_block > last_block || g.block_count - 1 > last_block - g.first_block)
        return -ERANGE;

    image = {};               // 先全部清零（tail=0, head=0, fault=0 等）
    image.geometry = g;       // 保存硬盘几何参数和 256 个数据中转槽的 DMA 地址
    // 关键细节：NVMe 刚建好的完成队列(CQ)内存全是 0，所以 SSD 写第一轮回执时会把 phase 标志位写成 1！
    // 因此我们一开始期待 phase == 1；等转满一圈(256 条)后再翻成 0，用来区分“新回执”和“上一圈的旧垃圾”。
    image.phase = 1;
    image.next_cid = first_cid; // 第一条 NVMe 命令的编号起点
    return 0;
}
} // namespace mflashkv::ascend
