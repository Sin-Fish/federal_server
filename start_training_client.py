"""
联邦学习系统 - 开始训练指令发送客户端
用于向服务器发送开始训练的指令
"""
import asyncio
import json
import websockets
from websockets.exceptions import ConnectionClosedOK, ConnectionClosedError


async def send_start_training_command(server_uri: str):
    """连接到服务器并发送开始训练指令"""
    try:
        async with websockets.connect(server_uri) as websocket:
            print(f"已连接到服务器: {server_uri}")
            
            # 构建开始训练的消息
            start_training_msg = {
                "type": "start_training_request"
            }
            
            # 发送消息
            await websocket.send(json.dumps(start_training_msg))
            print("开始训练指令已发送")
            
            # 等待服务器确认
            response = await websocket.recv()
            response_data = json.loads(response)
            print(f"收到服务器响应: {response_data}")
            
    except ConnectionClosedOK:
        print("WebSocket连接正常关闭")
    except ConnectionClosedError as e:
        print(f"WebSocket连接异常关闭: {e}")
    except Exception as e:
        print(f"发送开始训练指令时出错: {e}")


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="联邦学习系统开始训练指令发送客户端")
    parser.add_argument("--server-host", default="localhost", help="服务器地址")
    parser.add_argument("--server-port", type=int, default=8765, help="服务器端口")
    
    args = parser.parse_args()
    
    server_uri = f"ws://{args.server_host}:{args.server_port}"
    
    print(f"尝试连接到服务器: {server_uri}")
    asyncio.run(send_start_training_command(server_uri))


if __name__ == "__main__":
    main()