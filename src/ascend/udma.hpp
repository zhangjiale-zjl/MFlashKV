/*
 * 【文件导览】NPU 显存里存放的连接信息结构体定义（UDMA 硬件地址 + NVMe 状态）
 * - 你现在在：底层数据结构层（连接 CPU 建链代码与 NPU 核函数的桥梁）
 * - 上游是谁：src/ascend/link.cc 和 urma_host.cc 负责把这些结构体在 CPU 上填好，然后拷到 NPU 显存
 * - 下游是谁：src/ascend/queue_udma.cpp 里的 NPU AIV 核函数直接读这里的地址去发 UDMA 请求
 */
#pragma once
#include "queue.hpp"
#include "mflashkv/urma_uapi.h"

namespace mflashkv::ascend {
// 描述对端（SSD 所在的宿主机内存）暴露出来的 1 块远程内存区域
// 一共有 5 块这样的区域：NVMe 提交队列(SQ)、完成队列(CQ)、两个门铃(SQDB/CQDB)、以及 4KB 数据中转槽(DATA)
struct UdmaRegion {
    uint64_t eid[2], address; // 对端的身份地址（按硬件要求倒序存放）+ 这块内存的起始地址
    uint32_t tid, token;      // 访问权限凭证（类似“门禁卡号 + 密码”）
};

// NPU 自己私有的 UDMA 硬件队列（注意区分：这是“搬运工队列”，不是 SSD 的 NVMe 队列！）
// AIV 核每次想读写远端内存，都要往这个队列里填一张搬运工单（WQE），再按它的门铃
struct UdmaOwnedQueue {
    uint64_t sq, cq, sqdb, cqdb;       // UDMA 自己的提交队列、完成队列、提交门铃、完成门铃地址
    uint32_t sq_depth, cq_depth, head, tail; // 队列深度，以及当前写到哪(head)、回执收到哪(tail)
};

// 打包了 UDMA 搬运所需的全部硬件信息
struct UdmaEndpoint {
    UdmaRegion regions[MFLASHKV_URMA_DATA + 1]; // 对端 SSD 暴露出的 5 块内存窗口（SQ/CQ/SQDB/CQDB/DATA）
    UdmaOwnedQueue queue;                       // NPU 自己的 UDMA 搬运队列
    uint32_t tpn;                               // 建链后拿到的传输通道编号（Transport Number，相当于高速车道号）
};

// 这就是放进 NPU 对称显存 `storage` 里的真正完整对象（IoLink::device 指向的就是它）
struct DeviceLink : IoLinkDevice {
    Link link;             // NVMe 协议层的状态（队列指针、翻页标志、本地命令缓存等，定义在 queue.hpp）
    UdmaEndpoint endpoint; // UDMA 搬运层的地址与钥匙
    uint32_t max_polls;    // 等待 SSD 回执时的最大空等次数（防死循环）
};

// 把 SSD 端导出的 endpoint 文件解析并校验后，填进 link 和 device_endpoint（实现在 urma_host.cc）
int initialize_udma_link(Link& link, UdmaEndpoint& device_endpoint, const mflashkv_urma_endpoint& endpoint,
                         uint64_t first_block, uint64_t block_count, uint16_t first_cid = 0);
} // namespace mflashkv::ascend
