/*
 * 【文件导览】昇腾建链与拆链的完整实现（open_link / close_link，运行在 CPU 侧）
 * - 你现在在：连接建立层（对应 include/mflashkv/ascend.hpp 中的 open_link / close_link）
 * - 上游是谁：用户程序在 examples/ascend/block_io.hpp 里调用 open_link() 和 close_link()
 * - 下游是谁：调用 urma_host.cc 的 initialize_udma_link() 解析 SSD 信息，再调用昇腾 HCCP 和 URMA 库把通道连起来
 *
 * 【用大白话看懂建链 4 步曲（open_link）】
 *   1. initialize_udma_link：先验货，把 SSD 端导出的 endpoint 文件解析好。
 *   2. find_source + open_cpu：在 NPU 上找到自己的身份地址(EID)，在 CPU 侧 URMA 设备上开一个“对接窗口(jetty)”。
 *   3. open_npu：在 NPU 上建一条专属的 UDMA 搬运队列（sq/cq/门铃），记下它们的地址。
 *   4. import_target：把 NPU 队列和 CPU 侧窗口绑定连通，拿到高速车道号(tpn)，最后把整份配置拷到 NPU 显存里！
 */
#include "mflashkv/ascend.hpp"
#include "udma.hpp"
#include "host_device/shmemi_host_device_constant.h"
#include <hccp_ctx.h>
#include <hccp_async_ctx.h>
#include <hccp_async.h>
#include <ub/umdk/urma/urma_api.h>
#include <arpa/inet.h>
#include <unistd.h>
#include <cerrno>
#include <cstring>
#include <memory>
#include <new>

namespace mflashkv::ascend {
// CPU 侧保存的连接句柄集合：记着建链时向 URMA（CPU侧）和 HCCP（NPU侧）借来的所有资源，方便 close_link 时一一归还
// A context, private NPU SQ/CQ, and imported CTP belong to this link.
struct Connection {
    urma_context_t* cpu = nullptr; // CPU 侧 URMA 设备上下文
    urma_jfc_t* cq = nullptr;      // CPU 侧完成队列（JFC）
    urma_jfr_t* rq = nullptr;      // CPU 侧接收队列（JFR）
    urma_jetty_t* jetty = nullptr; // CPU 侧通信端点（Jetty，相当于“对接码头”）
    void* ra = nullptr;            // NPU 侧 HCCP/RA 通信上下文
    void* npu_cq = nullptr;        // NPU 侧 UDMA 完成队列句柄
    void* npu_jetty = nullptr;     // NPU 侧 UDMA 发送队列/码头句柄
    void* imported = nullptr;      // 导入对端码头后拿到的连接句柄
    bool process_exit_required = false; // 若 HCCP 拆链失败置为 true，提醒调用方直接退出进程、别释放显存
};

namespace {
// 1. 根据用户给的 IPv6 字符串(source_eid)，去查询这张物理 NPU 卡对应的 HCCP EID 完整信息
int find_source(const LinkOptions& options, HccpDevEidInfo& source)
{
    HccpEid eid{};
    if (inet_pton(AF_INET6, options.source_eid, eid.raw) != 1)
        return -EINVAL;
    RaInfo info{NETWORK_OFFLINE, options.physical_device};
    unsigned count = 0;
    if (RaGetDevEidInfoNum(info, &count))
        return -EIO;
    if (!count)
        return -ENODEV;
    std::unique_ptr<HccpDevEidInfo[]> entries(new (std::nothrow) HccpDevEidInfo[count]);
    if (!entries)
        return -ENOMEM;
    if (RaGetDevEidInfoList(info, entries.get(), &count))
        return -EIO;
    for (unsigned i = 0; i < count; ++i) {
        if (!std::memcmp(entries[i].eid.raw, eid.raw, sizeof(eid.raw))) {
            source = entries[i];
            return 0;
        }
    }
    return -ENODEV;
}

// 2. 在本机 CPU 侧的 URMA 设备上建立一个对接码头（context -> cq -> rq -> jetty），专门用来承接 NPU 的访问
int open_cpu(Connection& c, const char* device_name, const uint8_t* target_eid)
{
    auto* device = urma_get_device_by_name(const_cast<char*>(device_name));
    if (!device)
        return -ENODEV;
    uint32_t count = 0;
    auto* eids = urma_get_eid_list(device, &count);
    if (!eids)
        return -ENODEV;
    uint32_t index = UINT32_MAX;
    for (uint32_t i = 0; i < count; ++i) {
        if (!std::memcmp(eids[i].eid.raw, target_eid, sizeof(eids[i].eid.raw))) {
            index = eids[i].eid_index;
            break;
        }
    }
    urma_free_eid_list(eids);
    if (index == UINT32_MAX)
        return -ENODEV;
    c.cpu = urma_create_context(device, index);
    if (!c.cpu)
        return -EIO;

    urma_jfc_cfg_t cq{};
    cq.depth = 64;
    c.cq = urma_create_jfc(c.cpu, &cq);
    if (!c.cq)
        return -EIO;
    urma_jfr_cfg_t rq{};
    rq.depth = 32;
    rq.trans_mode = URMA_TM_RM;
    rq.jfc = c.cq;
    rq.max_sge = 1;
    c.rq = urma_create_jfr(c.cpu, &rq);
    if (!c.rq)
        return -EIO;
    urma_jetty_cfg_t jetty{};
    jetty.flag.bs.share_jfr = 1;
    jetty.shared.jfr = c.rq;
    jetty.jfs_cfg.depth = 32;
    jetty.jfs_cfg.trans_mode = URMA_TM_RM;
    jetty.jfs_cfg.max_sge = jetty.jfs_cfg.max_rsge = 1;
    jetty.jfs_cfg.jfc = c.cq;
    c.jetty = urma_create_jetty(c.cpu, &jetty);
    return c.jetty ? 0 : -EIO;
}

// 3. 在 NPU 侧通过 HCCP 创建一条专用的 UDMA 队列（包括提交队列 SQ、完成队列 CQ 和它们的门铃），
//    并把这些队列的虚拟地址填进 queue，后面拷到显存里让 AIV 核直接操作硬件！
int open_npu(Connection& c, unsigned physical_device, const HccpDevEidInfo& source,
             UdmaOwnedQueue& queue)
{
    CtxInitCfg cfg{};
    cfg.mode = NETWORK_OFFLINE;
    CtxInitAttr attr{};
    attr.phyId = physical_device;
    attr.ub.eidIndex = source.eidIndex;
    attr.ub.eid = source.eid;
    if (RaCtxInit(&cfg, &attr, &c.ra))
        return -EIO;

    CqInfoT cq{};
    cq.in.depth = shm::UDMA_CQ_DEPTH_DEFAULT;
    cq.in.ub.mode = JFC_MODE_USER_CTL_NORMAL;
    if (RaCtxCqCreate(c.ra, &cq, &c.npu_cq))
        return -EIO;
    QpCreateAttr qp{};
    qp.scqHandle = qp.rcqHandle = qp.srqHandle = c.npu_cq;
    qp.rqDepth = shm::UDMA_RQ_DEPTH_DEFAULT;
    // A full NVMe wave uses at most depth - 1 one-block payload WQEs.
    static_assert(shm::UDMA_SQ_DEPTH_DEFAULT >= depth);
    qp.sqDepth = shm::UDMA_SQ_DEPTH_DEFAULT;
    qp.transportMode = CONN_RM;
    qp.ub.mode = JETTY_MODE_USER_CTL_NORMAL;
    qp.ub.flag.bs.shareJfr = 1;
    qp.ub.jfsFlag.bs.errorSuspend = 1;
    qp.ub.rnrRetry = 7;
    qp.ub.errTimeout = 16;
    QpCreateInfo info{};
    if (RaCtxQpCreate(c.ra, &qp, &info, &c.npu_jetty))
        return -EIO;
    if (info.ub.wqebbSize != 64 || cq.out.cqeSize != 64)
        return -EPROTO;
    // 把新建好的 UDMA 队列地址和门铃地址记下来，等会拷给 NPU 核函数直接写
    queue.sq = info.ub.sqBuffVa;
    queue.cq = cq.out.bufAddr;
    queue.sqdb = info.ub.dbAddr;
    queue.cqdb = cq.out.swdbAddr;
    // HCCP 按“工作请求数”算深度，但硬件提交指针是按 64 字节基本块(BB)计数的，所以乘上单个请求最多占的 BB 数
    // HCCP sizes the SQ in work requests; its producer index counts 64-byte basic blocks.
    queue.sq_depth = qp.sqDepth * shm::UDMA_MAX_SQE_BB_NUM;
    queue.cq_depth = cq.in.depth;
    return 0;
}

// 4. 打通“NPU <-> CPU URMA”之间的传输通道（CTP）：
//    分别向 NPU 侧和 CPU 侧查询彼此可达的传输路径句柄，再把 CPU 侧码头(jetty)导入到 NPU 侧，拿到通道号 tpn
int import_target(Connection& c, const HccpDevEidInfo& source, uint32_t& tpn)
{
    GetTpCfg npu_cfg{};
    npu_cfg.flag.bs.ctp = 1;
    npu_cfg.transMode = CONN_RM;
    npu_cfg.localEid = source.eid;
    const auto& target = c.jetty->jetty_id;
    std::memcpy(npu_cfg.peerEid.raw, target.eid.raw, sizeof(target.eid.raw));
    HccpTpInfo npu_tp{};
    unsigned npu_count = 1;
    void* request = nullptr;
    if (RaGetTpInfoListAsync(c.ra, &npu_cfg, &npu_tp, &npu_count, &request))
        return -EIO;
    AsyncReqResult result{};
    int poll;
    while ((poll = RaGetAsyncReqResult(request, &result)) == OTHERS_EAGAIN)
        usleep(1000);
    if (poll || result.reqResult)
        return -EIO;

    urma_get_tp_cfg_t cpu_cfg{};
    cpu_cfg.flag.bs.ctp = 1;
    cpu_cfg.trans_mode = URMA_TM_RM;
    cpu_cfg.local_eid = target.eid;
    std::memcpy(cpu_cfg.peer_eid.raw, source.eid.raw, sizeof(source.eid.raw));
    urma_tp_info_t cpu_tp{};
    uint32_t cpu_count = 1;
    if (urma_get_tp_list(c.cpu, &cpu_cfg, &cpu_count, &cpu_tp))
        return -EIO;
    if (!npu_count || !cpu_count)
        return -ENETUNREACH;

    struct ImportKey {
        urma_jetty_id_t jetty;
        urma_transport_mode_t mode;
    } key{target, URMA_TM_RM};
    QpImportInfoT qp{};
    static_assert(sizeof(key) <= sizeof(qp.in.key.value));
    std::memcpy(qp.in.key.value, &key, sizeof(key));
    qp.in.key.size = sizeof(key);
    qp.in.ub.mode = JETTY_IMPORT_MODE_EXP;
    qp.in.ub.type = TARGET_TYPE_JETTY;
    qp.in.ub.tpType = URMA_CTP;
    auto& route = qp.in.ub.expImportCfg;
    route.tpHandle = npu_tp.tpHandle;
    route.peerTpHandle = cpu_tp.tp_handle;
    route.txPsn = route.rxPsn = 1;
    if (RaCtxQpImport(c.ra, &qp, &c.imported))
        return -EIO;
    tpn = qp.out.ub.tpn;
    return 0;
}

template<class T, class Destroy>
bool release_cpu(T*& handle, Destroy destroy)
{
    if (handle && destroy(handle))
        return false;
    handle = nullptr;
    return true;
}
} // namespace

// 告诉调用方：每建一条连接，需要在对称显存里预留多少字节（其实就是 DeviceLink 结构体的大小）
size_t link_storage_bytes()
{
    return sizeof(DeviceLink);
}

// 【对外接口】建立一条完整的 NPU -> SSD 直连隧道
int open_link(const LinkOptions& options, const mflashkv_urma_endpoint& wire,
              void* storage, IoLink* out)
{
    // 基本入参检查（注意 storage 必须满足 DeviceLink 的 64 字节对齐要求）
    if (!out || out->connection || !storage || reinterpret_cast<uintptr_t>(storage) % alignof(DeviceLink) ||
        !options.cpu_device || !options.source_eid || !options.max_polls)
        return -EINVAL;
    // 先在 CPU 栈上拼装好一份完整的 DeviceLink 镜像，等全部建链成功后再一口气拷到 NPU 显存
    DeviceLink image{};
    int rc = initialize_udma_link(image.link, image.endpoint, wire, options.first_block, options.block_count);
    if (rc)
        return rc;
    HccpDevEidInfo source{};
    rc = find_source(options, source);
    if (rc)
        return rc;

    auto* c = new (std::nothrow) Connection;
    if (!c)
        return -ENOMEM;
    out->connection = c;
    // 依次执行：开 CPU 码头 -> 开 NPU 队列 -> 双向绑定拿 tpn -> 拷贝配置到 NPU 显存
    rc = open_cpu(*c, options.cpu_device, wire.regions[0].eid);
    if (!rc)
        rc = open_npu(*c, options.physical_device, source, image.endpoint.queue);
    if (!rc)
        rc = import_target(*c, source, image.endpoint.tpn);
    image.max_polls = options.max_polls;
    if (!rc && aclrtMemcpy(storage, sizeof(image), &image, sizeof(image), ACL_MEMCPY_HOST_TO_DEVICE))
        rc = -EIO;
    if (rc) {
        // 任何一步失败都要顺手把已经申请的资源清理掉
        const int cleanup = close_link(out);
        return cleanup ? cleanup : rc;
    }
    out->device = static_cast<DeviceLink*>(storage);
    return 0;
}

// 【对外接口】拆除连接，按申请的逆序依次归还 NPU 侧 HCCP 资源和 CPU 侧 URMA 资源
int close_link(IoLink* link)
{
    if (!link)
        return -EINVAL;
    auto* c = link->connection;
    if (!c)
        return 0;
    if (c->process_exit_required)
        return kProcessExitRequired;
    link->device = nullptr;
    // 先拆 NPU 侧 HCCP 资源；如果销毁报错，底层硬件可能还在占着句柄和显存，
    // 此时直接标记 process_exit_required 并返回 -EOWNERDEAD，让上层直接退出进程而不是强行释放内存。
    // HCCP can consume its handle even when the underlying destroy fails.
    // Stop here on error: dependencies and memory stay live until process exit.
    if ((c->imported && RaCtxQpUnimport(c->ra, c->imported)) ||
        (c->npu_jetty && RaCtxQpDestroy(c->npu_jetty)) ||
        (c->npu_cq && RaCtxCqDestroy(c->ra, c->npu_cq)) ||
        (c->ra && RaCtxDeinit(c->ra))) {
        c->process_exit_required = true;
        return kProcessExitRequired;
    }
    c->imported = c->npu_jetty = c->npu_cq = c->ra = nullptr;
    // 再拆 CPU 侧 URMA 资源（如果这里失败，返回 -EIO，允许上层重试）
    if (!release_cpu(c->jetty, urma_delete_jetty) || !release_cpu(c->rq, urma_delete_jfr) ||
        !release_cpu(c->cq, urma_delete_jfc) || !release_cpu(c->cpu, urma_delete_context))
        return -EIO;
    delete c;
    link->connection = nullptr;
    return 0;
}
} // namespace mflashkv::ascend
