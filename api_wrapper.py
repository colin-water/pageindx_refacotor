from fastapi import FastAPI, UploadFile, File, Form, HTTPException
import os
import json
import uvicorn
from tempfile import NamedTemporaryFile
import tiktoken
import openai
from openai import AsyncOpenAI
import json
import os
from tenacity import (
    retry,
    wait_exponential,
    stop_after_attempt,
    retry_if_exception_type,
)
from fastapi.responses import StreamingResponse

# 拦截原本的获取 tokenizer 方法
original_encoding_for_model = tiktoken.encoding_for_model


def patched_encoding_for_model(model_name: str):
    # 如果发现是 deepseek，就强行让它用 OpenAI 的通用词表 (cl100k_base)
    if "deepseek" in model_name.lower():
        return tiktoken.get_encoding("cl100k_base")
    return original_encoding_for_model(model_name)


# 替换掉系统的默认方法
tiktoken.encoding_for_model = patched_encoding_for_model
# 直接导入官方处理 MD 的核心异步函数
from pageindex.page_index_md import md_to_tree

app = FastAPI(title="PageIndex MD-to-Tree Service")

# 确保数据保存目录存在
os.makedirs("data/indices", exist_ok=True)


# 捕获 OpenAI 抛出的网络错误或限流错误进行重试
# 初始等待 2 秒，最多等待 10 秒，最大重试 5 次
@retry(
    wait=wait_exponential(multiplier=1, min=2, max=10),
    stop=stop_after_attempt(5),
    retry=retry_if_exception_type(
        (openai.APIConnectionError, openai.RateLimitError, openai.InternalServerError)
    ),
)
async def safe_llm_call(client, messages, temperature=0.1, stream=False):
    return await client.chat.completions.create(
        model="deepseek-chat", messages=messages, temperature=temperature, stream=stream
    )


@app.post("/build_index")
async def build_index(file: UploadFile = File(...), doc_id: str = Form(...)):
    if not file.filename.lower().endswith((".md", ".markdown")):
        raise HTTPException(status_code=400, detail="Must be a Markdown file")

    # 1. PageIndex 的源码要求传入文件路径，所以我们需要把接收到的文件先存成临时文件
    suffix = os.path.splitext(file.filename)[1]
    with NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        content = await file.read()
        temp_file.write(content)
        temp_path = temp_file.name

    try:
        # 2. 调用 PageIndex 核心 MD 处理逻辑
        # 使用你期望的 deepseek-chat 模型，其他参数保持与官方一致
        tree_structure = await md_to_tree(
            md_path=temp_path,
            model="deepseek-chat",
            # --- 结构控制 ---
            if_thinning=False,  # 不开启瘦身，保留完整的 Markdown 标题层级
            min_token_threshold=5000,  # 即使不开启，占位即可
            # --- 内容生成控制 ---
            if_add_node_summary="yes",  # 开启摘要（给寻路用）
            summary_token_threshold=150,  # 正文超过 150 个词的章节才生成摘要，省 Token
            if_add_doc_description="no",  # 暂不需要全文总结
            # --- RAG 必需的数据留存 ---
            if_add_node_text="yes",  # 极其重要：保留原文本给后续的 LLM 用
            if_add_node_id="yes",  # 极其重要：生成寻路坐标
        )

        # 3. 将生成的结构保存为 JSON
        index_path = f"data/indices/{doc_id}.json"
        with open(index_path, "w", encoding="utf-8") as f:
            json.dump(tree_structure, f, indent=2, ensure_ascii=False)

        return {
            "status": "success",
            "doc_id": doc_id,
            "message": "Index successfully built and saved",
            "tree": tree_structure,
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        # 4. 清理临时文件
        if os.path.exists(temp_path):
            os.remove(temp_path)


@app.post("/query")
async def retrieve_context_for_llm(doc_id: str = Form(...), question: str = Form(...)):
    """
    专门为其他 LLM 或 Agent 提供上下文文本的接口。
    只负责检索（Retrieval），不负责总结（Generation）。
    """
    index_path = f"data/indices/{doc_id}.json"
    if not os.path.exists(index_path):
        raise HTTPException(status_code=404, detail="Index not found")

    # 1. 读取我们刚刚生成的树状索引 JSON
    with open(index_path, "r", encoding="utf-8") as f:
        tree_data = json.load(f)

    # 2. 扁平化树结构，提取所有节点的大纲和正文
    nodes_summary = []
    node_texts = {}

    # 这是一个无脑递归函数，不管官方 JSON 是嵌套 children 还是 sub_nodes，它都能全抓出来
    def flatten_tree(data):
        if isinstance(data, dict):
            # 兼容官方各种可能的 key 命名
            n_id = data.get("node_id") or data.get("id")
            title = data.get("header") or data.get("title") or "未命名章节"
            summary = data.get("summary", "")
            text = data.get("text", "")

            if n_id is not None:
                nodes_summary.append(
                    f"节点ID: {n_id} | 章节标题: {title} | 章节摘要: {summary}"
                )
                node_texts[str(n_id)] = text

            for k, v in data.items():
                if isinstance(v, (dict, list)):
                    flatten_tree(v)
        elif isinstance(data, list):
            for item in data:
                flatten_tree(item)

    flatten_tree(tree_data)

    API_KEY = os.getenv("OPENAI_API_KEY")
    BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com/v1")
    client = AsyncOpenAI(api_key=API_KEY, base_url=BASE_URL)

    # 仅执行寻路推理
    search_prompt = f"""分析以下文档大纲，找出最可能回答 "{question}" 的节点ID。
仅回复ID数字，用逗号分隔。如果没有，回复NONE。
大纲：\n{chr(10).join(nodes_summary)}"""

    search_response = await safe_llm_call(
        client=client,
        messages=[{"role": "user", "content": search_prompt}],
    )

    selected_ids_str = search_response.choices[0].message.content.strip()
    selected_ids = [
        s.strip() for s in selected_ids_str.split(",") if s.strip() in node_texts
    ]

    if not selected_ids or selected_ids_str == "NONE":
        return {
            "status": "success",
            "context_text": "",  # 没有找到上下文
            "reasoning_path": [],
        }

    # 直接把命中节点的原生文本拼接起来，提供给外部 LLM
    retrieved_texts = "\n\n".join([node_texts[n_id] for n_id in selected_ids])

    return {
        "status": "success",
        "context_text": retrieved_texts,  # 外部 LLM 可以直接把这段拼进它的 Prompt 里
        "reasoning_path": selected_ids,
    }


@app.post("/query_stream")
async def query_index_stream(doc_id: str = Form(...), question: str = Form(...)):
    index_path = f"data/indices/{doc_id}.json"
    if not os.path.exists(index_path):
        raise HTTPException(status_code=404, detail="Index not found for this doc_id")

    # 1. 读取并扁平化树结构 (沿用之前的 flatten_tree 逻辑)
    with open(index_path, "r", encoding="utf-8") as f:
        tree_data = json.load(f)

    nodes_summary = []
    node_texts = {}

    def flatten_tree(data):
        if isinstance(data, dict):
            n_id = data.get("node_id") or data.get("id")
            title = data.get("header") or data.get("title") or "未命名"
            summary = data.get("summary", "")
            text = data.get("text", "")
            if n_id is not None:
                nodes_summary.append(f"ID:{n_id} | 标题:{title} | 摘要:{summary}")
                node_texts[str(n_id)] = text
            for k, v in data.items():
                if isinstance(v, (dict, list)):
                    flatten_tree(v)
        elif isinstance(data, list):
            for item in data:
                flatten_tree(item)

    flatten_tree(tree_data)

    API_KEY = os.getenv("OPENAI_API_KEY")
    BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com/v1")
    client = AsyncOpenAI(api_key=API_KEY, base_url=BASE_URL)

    # 步骤 1: 寻路 (不流式，需要模型思考完才能决定去哪找)
    search_prompt = f"""分析以下文档大纲，找出最可能回答 "{question}" 的节点ID。
仅回复ID数字，用逗号分隔。如果没有，回复NONE。
大纲：\n{chr(10).join(nodes_summary)}"""

    search_response = await safe_llm_call(
        client=client,
        messages=[{"role": "user", "content": search_prompt}],
    )
    selected_ids_str = search_response.choices[0].message.content.strip()
    selected_ids = [
        s.strip() for s in selected_ids_str.split(",") if s.strip() in node_texts
    ]

    # 步骤 2: 提取文本并准备流式生成器
    async def generate_answer():
        if not selected_ids or selected_ids_str == "NONE":
            yield "根据文档内容，我没有找到与您的问题相关的信息。"
            return

        retrieved_texts = "\n\n".join(
            [
                f"--- 章节内容 (ID: {n_id}) ---\n{node_texts[n_id]}"
                for n_id in selected_ids
            ]
        )

        answer_prompt = f"请基于以下提取的文档章节内容，详尽回答用户的问题。\n文档内容：\n{retrieved_texts}\n\n问题：{question}"

        # 开启流式请求 stream=True
        stream_response = await safe_llm_call(
            client=client,
            messages=[{"role": "user", "content": answer_prompt}],
            temperature=0.3,
            stream=True,
        )

        # 逐块 yield 给前端
        async for chunk in stream_response:
            content = chunk.choices[0].delta.content
            if content is not None:
                yield content

    # 返回流式响应，媒体类型使用 text/event-stream 适配大模型打字机效果
    return StreamingResponse(generate_answer(), media_type="text/event-stream")


if __name__ == "__main__":
    port = int(os.getenv("PORT", 8001))
    uvicorn.run("api_wrapper:app", host="0.0.0.0", port=port)
