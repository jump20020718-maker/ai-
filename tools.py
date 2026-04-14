# -*- coding: utf-8 -*-
"""
Agent 工具定义：查订单、查物流、退货退款、导购推荐、知识库检索
每个工具函数返回字符串结果，供 LLM 作为上下文使用
"""
import json

from mock_data import ORDERS, LOGISTICS, PRODUCTS
from knowledge_base import kb


# ========== 工具函数 ==========

def search_knowledge(query: str, category: str = "") -> str:
    """知识库检索：根据用户问题搜索 FAQ、商品信息、售后规则等"""
    cat = category if category else None
    results = kb.search(query, top_k=3, category=cat)

    if not results and cat:
        return "未在知识库中找到相关信息。"
    pieces = []
    for r in results:
        pieces.append(f"【{r['title']}】{r['content']}")
    return "\n\n".join(pieces)


def _find_order_by_tracking(tracking_no: str) -> dict | None:
    """通过物流单号反查订单"""
    if not tracking_no:
        return None
    tn = tracking_no.strip().upper()
    for o in ORDERS.values():
        if (o.get("tracking_no") or "").upper() == tn:
            return o
    return None


def query_order(order_id: str = "", tracking_no: str = "") -> str:
    """查询订单信息：输入订单号或物流单号，返回订单详情"""
    order = ORDERS.get(order_id.strip().upper()) if order_id else None
    if not order and tracking_no:
        order = _find_order_by_tracking(tracking_no)
    if not order:
        key = order_id or tracking_no
        return f"未找到与 {key} 关联的订单，请确认订单号或物流单号是否正确。"
    items_str = "、".join([f"{it['name']}×{it['qty']}" for it in order["items"]])
    return (
        f"订单号：{order['order_id']}\n"
        f"客户：{order['user_name']}\n"
        f"商品：{items_str}\n"
        f"总金额：¥{order['total_amount']}\n"
        f"订单状态：{order['status']}\n"
        f"支付状态：{order['payment_status']}\n"
        f"下单时间：{order['created_at']}\n"
        f"发货时间：{order['shipped_at'] or '尚未发货'}\n"
        f"签收时间：{order['delivered_at'] or '尚未签收'}\n"
        f"收货地址：{order['shipping_address']}\n"
        f"物流单号：{order['tracking_no'] or '暂无'}\n"
        f"快递公司：{order['carrier'] or '暂无'}"
    )


def query_logistics(tracking_no: str = "", order_id: str = "") -> str:
    """查询物流信息：通过快递单号或订单号查询物流轨迹"""
    # 先尝试通过订单号找到物流单号
    if not tracking_no and order_id:
        order = ORDERS.get(order_id.strip().upper())
        if order and order.get("tracking_no"):
            tracking_no = order["tracking_no"]
        elif order:
            return f"订单 {order_id} 当前状态为「{order['status']}」，暂无物流信息。"
        else:
            return f"未找到订单 {order_id}。"

    logistics = LOGISTICS.get(tracking_no.strip())
    if not logistics:
        return f"未找到快递单号为 {tracking_no} 的物流信息。"

    nodes_str = "\n".join([f"  {n['time']} - {n['desc']}" for n in logistics["nodes"]])
    return (
        f"快递单号：{logistics['tracking_no']}\n"
        f"快递公司：{logistics['carrier']}\n"
        f"当前状态：{logistics['status']}\n"
        f"物流轨迹：\n{nodes_str}"
    )


def check_return_eligibility(order_id: str = "", reason: str = "", tracking_no: str = "") -> str:
    """检查退货退款资格：输入订单号或物流单号和退货原因，判断是否符合退货条件"""
    order = ORDERS.get(order_id.strip().upper()) if order_id else None
    if not order and tracking_no:
        order = _find_order_by_tracking(tracking_no)
        if order:
            order_id = order["order_id"]
    if not order:
        key = order_id or tracking_no
        return f"未找到与 {key} 关联的订单，请确认订单号或物流单号。"

    if order["status"] == "已取消":
        return f"订单 {order_id} 已取消，无需再申请退货。"

    if order["payment_status"] == "已退款":
        return f"订单 {order_id} 已退款，请勿重复申请。"

    if order["status"] == "待发货":
        return (
            f"订单 {order_id} 尚未发货，可以直接取消订单并退款。\n"
            f"退款金额：¥{order['total_amount']}，将在3-5个工作日内原路退回。\n"
            f"如需取消，请确认后我帮您操作。"
        )

    if order["status"] == "运输中":
        return (
            f"订单 {order_id} 正在运输中，建议您收货后再申请退货。\n"
            f"如确实需要拒收，请在快递派送时直接拒收，拒收后系统将自动启动退款流程。"
        )

    if order["status"] == "已签收":
        delivered = order.get("delivered_at", "")
        return (
            f"订单 {order_id} 已于 {delivered} 签收。\n"
            f"退货规则：\n"
            f"- 未拆封：签收后7天内支持无理由退货，退货运费由买家承担。\n"
            f"- 已拆封：仅限质量问题（变质、漏液、与描述不符），需提供照片/视频证据，签收后15天内申请。\n"
            f"- 跨境商品退货周期约15个工作日。\n"
            f"退款金额：¥{order['total_amount']}，审核通过后3-5个工作日退回。\n\n"
            f"请告知：商品是否已拆封？退货原因是什么？"
        )

    return f"订单 {order_id} 状态为「{order['status']}」，请联系人工客服处理。"


def submit_return_request(order_id: str = "", reason: str = "", is_opened: bool = False, tracking_no: str = "") -> str:
    """提交退货退款申请（模拟），支持订单号或物流单号"""
    order = ORDERS.get(order_id.strip().upper()) if order_id else None
    if not order and tracking_no:
        order = _find_order_by_tracking(tracking_no)
        if order:
            order_id = order["order_id"]
    if not order:
        key = order_id or tracking_no
        return f"未找到与 {key} 关联的订单。"
    return (
        f"[OK] 退货申请已提交！\n"
        f"订单号：{order_id}\n"
        f"退货原因：{reason}\n"
        f"商品状态：{'已拆封' if is_opened else '未拆封'}\n"
        f"预计退款金额：¥{order['total_amount']}\n"
        f"处理时效：审核1-2个工作日，退款到账3-5个工作日。\n"
        f"请将商品寄回至：上海市闵行区虹桥商务区xx号 退货仓（请在包裹内附上订单号）。"
    )


def recommend_products(need: str, skin_type: str = "", budget: str = "") -> str:
    """导购推荐：根据用户需求、肤质和预算推荐商品"""
    results = kb.search(need, top_k=3)
    # 同时搜索商品
    product_results = kb.search(need, top_k=3, category="商品信息")

    recommended_skus = set()
    pieces = []

    # 从知识库导购建议中提取
    for r in results:
        if r["category"] in ("导购", "商品FAQ"):
            pieces.append(f"【参考】{r['content']}")

    # 从商品库直接推荐
    for r in product_results:
        p = PRODUCTS.get(r["id"])
        if p and p["sku_id"] not in recommended_skus:
            recommended_skus.add(p["sku_id"])
            stock_info = f"有货（库存{p['stock']}件）" if p["stock"] > 0 else "暂时缺货"
            pieces.append(
                f"【推荐】{p['name']}（{p['sku_id']}）\n"
                f"  品牌：{p['brand']} | 价格：¥{p['price']} | 规格：{p['specs']}\n"
                f"  适用：{p['suitable_for']}\n"
                f"  库存：{stock_info}"
            )

    if not pieces:
        return "暂时没有找到完全匹配的推荐，请告诉我您的具体需求（如肤质、功效偏好、预算），我再帮您挑选。"
    return "\n\n".join(pieces)


def check_stock(sku_id: str = "", product_name: str = "") -> str:
    """查询库存：通过SKU或商品名查询库存"""
    if sku_id:
        p = PRODUCTS.get(sku_id.strip().upper())
        if p:
            if p["stock"] > 0:
                return f"{p['name']}（{p['sku_id']}）当前库存 {p['stock']} 件，可正常下单。"
            else:
                return f"{p['name']}（{p['sku_id']}）当前缺货，预计1-2周后补货，您可以先加入心愿单，到货后我们会通知您。"
    if product_name:
        product = kb.get_product(product_name)
        if product:
            if product["stock"] > 0:
                return f"{product['name']}（{product['sku_id']}）当前库存 {product['stock']} 件，可正常下单。"
            else:
                return f"{product['name']}（{product['sku_id']}）当前缺货，预计1-2周后补货。"
    return "未找到该商品，请提供准确的商品名称或SKU编号。"


def escalate_to_human(reason: str, summary: str = "") -> str:
    """转接人工客服"""
    return (
        f"正在为您转接人工客服。\n"
        f"转接原因：{reason}\n"
        f"{'对话摘要：' + summary if summary else ''}\n"
        f"预计等待时间：1-3分钟。工作时间：周一至周日 9:00-22:00。\n"
        f"如在非工作时间，我们将在次日优先处理您的问题。"
    )


# ========== 工具注册表（供 agent 和 LLM function calling 使用） ==========

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "search_knowledge",
            "description": "搜索知识库，查找商品信息、FAQ、售后规则、优惠活动等。当用户询问商品详情、使用方法、成分、退货规则、活动信息等知识性问题时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "用户的问题或搜索关键词"},
                    "category": {
                        "type": "string",
                        "description": "限定搜索类别，可选：售后规则、物流、商品FAQ、优惠活动、导购、商品信息。留空则全库搜索。",
                        "enum": ["售后规则", "物流", "商品FAQ", "优惠活动", "导购", "商品信息", ""],
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_order",
            "description": "查询订单详情。可以用订单号或物流单号查询订单状态、商品、金额、发货等信息。",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "订单号，如 ORD20250301001"},
                    "tracking_no": {"type": "string", "description": "物流单号（如没有订单号时使用）"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_logistics",
            "description": "查询物流轨迹。通过快递单号或订单号查询物流进度和节点信息。",
            "parameters": {
                "type": "object",
                "properties": {
                    "tracking_no": {"type": "string", "description": "快递单号"},
                    "order_id": {"type": "string", "description": "订单号（如没有快递单号，可用订单号查）"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_return_eligibility",
            "description": "检查退货退款资格。当用户想退货、退款、换货时，先调用此工具判断是否符合条件。可用订单号或物流单号定位订单。",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "订单号"},
                    "tracking_no": {"type": "string", "description": "物流单号（如用户只提供物流单号时使用）"},
                    "reason": {"type": "string", "description": "退货原因"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_return_request",
            "description": "提交退货退款申请。在确认用户符合退货条件且用户同意后调用。可用订单号或物流单号定位订单。",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "订单号"},
                    "tracking_no": {"type": "string", "description": "物流单号（如用户只提供物流单号时使用）"},
                    "reason": {"type": "string", "description": "退货原因"},
                    "is_opened": {"type": "boolean", "description": "商品是否已拆封"},
                },
                "required": ["reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "recommend_products",
            "description": "导购推荐。根据用户的护肤需求、肤质、预算等推荐合适的商品。",
            "parameters": {
                "type": "object",
                "properties": {
                    "need": {"type": "string", "description": "用户需求描述，如：美白、保湿、抗老、敏感肌护肤等"},
                    "skin_type": {"type": "string", "description": "用户肤质，如：油皮、干皮、混油、敏感肌"},
                    "budget": {"type": "string", "description": "预算范围"},
                },
                "required": ["need"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_stock",
            "description": "查询商品库存。当用户询问某商品是否有货、库存情况时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "sku_id": {"type": "string", "description": "商品SKU编号"},
                    "product_name": {"type": "string", "description": "商品名称"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "escalate_to_human",
            "description": "转接人工客服。当问题超出AI处理能力、用户明确要求转人工、涉及高风险操作（大额赔付、争议）时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {"type": "string", "description": "转接原因"},
                    "summary": {"type": "string", "description": "对话摘要，方便人工客服接手"},
                },
                "required": ["reason"],
            },
        },
    },
]

# 工具函数映射
TOOL_FUNCTIONS = {
    "search_knowledge": search_knowledge,
    "query_order": query_order,
    "query_logistics": query_logistics,
    "check_return_eligibility": check_return_eligibility,
    "submit_return_request": submit_return_request,
    "recommend_products": recommend_products,
    "check_stock": check_stock,
    "escalate_to_human": escalate_to_human,
}
