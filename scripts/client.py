# -*- coding: utf-8 -*-
import json
import http.client
import argparse
import sys
import time

def test_inference(url):
    """
    通过 HTTP 向已启动的服务发送推理测试请求。
    """
    host = url
    if ":" not in url:
        host = "%s:8080" % url
        
    print("正在尝试连接推理服务: %s ..." % host)
    
    # 创建 HTTP 连接
    conn = http.client.HTTPConnection(host, timeout=30)
    try:
        # 获取可用模型列表进行初步检测
        conn.request("GET", "/v1/models")
        resp = conn.getresponse()
        if resp.status != 200:
            print("❌ 获取模型信息失败 (状态码: %s)" % resp.status)
            return
            
        models_data = json.loads(resp.read().decode('utf-8'))
        model_id = models_data["data"][0]["id"]
        print("✅ 连接成功。当前加载的模型: %s" % model_id)

        # 构建对话请求消息体
        prompt = {
            "model": model_id,
            "messages": [
                {"role": "user", "content": "你好，请用一句话证明你运行正常。"}
            ],
            "max_tokens": 64
        }
        
        print("\n正在发送对话测试请求...")
        start_time = time.time()
        
        headers = {"Content-Type": "application/json"}
        conn.request("POST", "/v1/chat/completions", json.dumps(prompt), headers)
        resp = conn.getresponse()
        
        if resp.status == 200:
            result = json.loads(resp.read().decode('utf-8'))
            answer = result["choices"][0]["message"]["content"]
            duration = time.time() - start_time
            print("\n✨ [模型回复]:")
            print("-" * 40)
            print(answer.strip())
            print("-" * 40)
            print("耗时: %.2f 秒" % duration)
        else:
            print("❌ 请求异常 (状态码: %s)" % resp.status)
            
    except Exception as e:
        print("❌ 无法连接到服务：%s" % str(e))
    finally:
        conn.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BitNet API 连通性测试工具")
    parser.add_argument("--url", default="127.0.0.1:8080", help="推理服务的地址 (host:port)")
    args = parser.parse_args()
    
    test_inference(args.url)
