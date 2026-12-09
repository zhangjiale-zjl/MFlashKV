/*
 * 【文件导览】昇腾（Ascend）对外公开的 Host 侧 API 头文件
 * - 你现在在：昇腾公共接口层（第 3 站）
 * - 上游是谁：用户程序（如 examples/ascend/block_io.hpp）只包含这个头文件就能调完所有功能
 * - 下游是谁（按函数跳转）：
 *     - link_storage_bytes / open_link / close_link -> 实现在 src/ascend/link.cc
 *     - submit_batches / finish_batches             -> 实现在 src/ascend/queue_udma.cpp
 *
 * 【一句话看懂全部 5 个接口】
 *   1. link_storage_bytes()：问清楚建一条连接要借多大一块对称显存。
 *   2. open_link()：打通 NPU 到本机 SSD 的直连隧道。
 *   3. submit_batches()：让 NPU 下单 + 按 SSD 门铃（发第一波请求）。
 *   4. finish_batches()：让 NPU 等 SSD 干完 + 把数据拉回显存（收尾所有波次）。
 *   5. close_link()：拆掉隧道，回收资源。
 */
#pragma once
#include "batch.hpp"
#include "urma_uapi.h"
#include <acl/acl_rt.h>
#include <cerrno>
#include <cstddef>

namespace mflashkv::ascend {
struct Connection; // CPU/HCCP 侧连接资源句柄（具体字段藏在 src/ascend/link.cc 里，不暴露给外部）

// 建立连接时的配置项（相当于填“开户申请表”）
struct LinkOptions {
    unsigned physical_device = 0;     // 物理 NPU 卡号（给 HCCP 通信库识别具体是哪张卡）
    const char* cpu_device = nullptr; // 本机 CPU 侧的 URMA 设备名（由它把 SSD 的内存窗口暴露出来）
    const char* source_eid = nullptr; // 本张 NPU 的网络身份地址（EID，写成 IPv6 字符串形式）
    uint64_t first_block = 0;         // 允许这条连接访问的起始 4KB 块号（类似划分给它的盘区起点）
    uint64_t block_count = 0;         // 允许访问的块数；填 0 表示从 first_block 一直到整块盘末尾
    uint32_t max_polls = 100000;      // 每波等待 SSD 回执时，最多空等多少次；超过就判超时，防止死等卡死
};

// 代表一条已经打通的“NPU <-> SSD 直连隧道”
struct IoLink {
    IoLinkDevice* device = nullptr;   // 放在 NPU 显存里的连接状态地址（填进 IoBatch::link 给 NPU 核看）
    Connection* connection = nullptr; // 放在 CPU 内存里的连接句柄（给 close_link 释放资源用）
    IoLink() = default;
    IoLink(const IoLink&) = delete;            // 禁止拷贝，防止同一条隧道被关两次
    IoLink& operator=(const IoLink&) = delete;
};

// 使用前提（重要！）：
// 1. 调用前必须先初始化 ACLSHMEM 并选好 NPU 卡；每条 IoLink 只能绑定到“当前进程选中的那张 NPU 卡 ↔ SSD”，
//    多张卡都要连 SSD 时，各卡在自己的进程里分别建链（每条链独占 SSD 的一个队列）；
// 2. 每条连接需要调用方提前通过 aclshmem_malloc 分一块 link_storage_bytes() 大小、64 字节对齐的对称显存，借给它直到 close_link 成功；
// 3. 读写数据用的 4KB 页面也必须来自 aclshmem_malloc 分配的对称显存（不是普通 aclrtMalloc），因为只有对称显存提前办好了 UDMA 硬件访问通行证；
// 4. SSD 目标端和 CPU URMA 设备必须跟 NPU 在同一台机器上；所有接口返回 0 表示成功，负数表示 -errno 错误码。
// The caller initializes ACLSHMEM and selects the corresponding ACL device.
// Each link borrows link_storage_bytes() bytes of 64-byte-aligned symmetric
// HBM until close_link succeeds. Payload pages also come from symmetric HBM.
// The target and CPU URMA device must be on this host. Calls return 0 / -errno.
size_t link_storage_bytes();
[[nodiscard]] int open_link(const LinkOptions&, const mflashkv_urma_endpoint&,
                            void* registered_link_storage, IoLink*);

// 关闭连接时的安全须知：
// - 必须等所有 NPU 任务跑完后再调 close_link；
// - 如果返回 -EIO，说明 CPU 侧 URMA 资源没释放干净，可以重试；
// - 如果返回 kProcessExitRequired（即 -EOWNERDEAD），说明 HCCP 底层拆链失败了，
//   此时千万不要释放对称显存，直接保留它们直到进程退出（防止硬件还在访问导致崩溃）。
// Complete device work and retire graph references before closing.
// -EIO from close_link retains CPU URMA resources for a retry. If open_link
// fails with link.connection set, use close_link to finish cleanup.
// kProcessExitRequired from open_link or close_link means HCCP teardown failed.
// Keep symmetric HBM and the target registrations alive until process exit.
inline constexpr int kProcessExitRequired = -EOWNERDEAD;
[[nodiscard]] int close_link(IoLink*);

// 下发与收尾接口（每个 IoLink 由 1 个 AIV 核负责驱动）：
// - submit_batches 和 finish_batches 必须提交到同一条有序的 aclrtStream 上；
// - 读盘时，NPU 会在确认 SSD 已经把数据准备好之后，再把数据搬回显存。
// One AIV worker per link. Use the same ordered stream for submit and finish.
// A read transfers each payload after its successful NVMe completion.
[[nodiscard]] int submit_batches(const IoBatch* batches, uint32_t num_batches,
                                 aclrtStream stream, Operation op);
[[nodiscard]] int finish_batches(const IoBatch* batches, uint32_t num_batches,
                                 aclrtStream stream);
} // namespace mflashkv::ascend
