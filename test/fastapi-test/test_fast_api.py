"""
    该案例演示了fastapi的使用
    fastapi-test：
        概念：web开发框架，用于快速的开发web服务(接口)
        # 最简单的fastapi案例
        # 拦截客户端请求，将请求交给标记的方法进行处理
        @app.get("/hello")
        def say_hello():
            return {"hello":"world"}
        如何接收客户端传递的参数
            请求参数
                前端请求方式:http://服务器ip:端口号/请求接口?参数1=值1&参数2=值2
                @app.get("/login")
                def login(参数1,参数2):
                    return {"username": username, "password": password}
            路径参数---适合restful风格的开发
                前端请求方式:http://服务器ip:端口号/请求接口/参数1/参数2
                 @app.get("/student/{std_id}")
                 @app.delete("/student/{std_id}")
                `def login(参数1,参数2):
                    return {"学生id": std_id}`
            请求体参数
                只有put和post请求方式支持
                class User(BaseModel):
                    username: str
                    password: str

                @app.post("/login")
                def login(user:User):
                    return {"username": user.username, "password": user.password}

        如何向客户端返回数据
            JSONResponse（最常用）---默认响应类型就是JSONResponse
            @app.post("/login")
            def login(user:User):
                # return {"username": user.username, "password": user.password}
                return JSONResponse({"username": user.username, "password": user.password})
            FileResponse---一般用于文件下载
            @app.get("/download")
            def download():
                pdf_path = str(PROJECT_ROOT / "doc" / "hak180产品安全手册.pdf")
                # 返回文件并指定下载文件名
                return FileResponse(
                    path=pdf_path,
                    filename="hak180安全手册xxx.pdf",
                    media_type=guess_type("hak180产品安全手册.pdf")[0]
                )
            HTMLResponse
                @app.get("/hello")
                def hello(name: str = "游客"):
                    html_content = f'''
                    <html>
                        <body>
                            <h1>你好，{name}！</h1>
                        </body>
                    </html>
                    '''
                    return HTMLResponse(content=html_content, status_code=200)
            PlainTextResponse
                @app.get("/text")
                def get_text():
                    # return "这是纯文本响应"
                    return PlainTextResponse(content="这是纯文本响应", status_code=200)
            RedirectResponse
                @app.get("/old-path")
                def redirect_old_path():
                    # 重定向到 /new-path，状态码 307 表示临时重定向
                    return RedirectResponse(url="/new-path", status_code=307)

                @app.get("/new-path")
                def new_path():
                    return {"message": "这是新接口"}

            StreamingResponse
                async def generate_stream():
                # 模拟流式输出（逐字返回）
                words = ["你", "好", "，", "这", "是", "流", "式", "响", "应"]
                for word in words:
                    await asyncio.sleep(0.5)
                    yield word.encode("utf-8")  # 流式输出需返回字节流

            @app.get("/stream")
            async def stream_response():
                return StreamingResponse(generate_stream(), media_type="text/event-stream")

        文件上传
            @app.post("/upload")
            async def upload(file: UploadFile):
                try:

                    file_path_obj:Path = PROJECT_ROOT / "output" / file.filename
                    data = await file.read()
                    file_path_obj.write_bytes(data)

                    return JSONResponse(
                        status_code=200,
                        content={
                            "code": 0,
                            "msg": "文件上传成功",
                            "data": {
                                "filename": file.filename,
                                "content_type": file.content_type,
                                "file_size": f"{file.size} 字节",  # 文件大小
                            }
                        }
                    )
                except Exception as e:
                    # 异常捕获：返回友好的错误信息
                    raise HTTPException(status_code=500,detail=f"文件上传失败：{str(e)}")

        后台任务
            # 定义一个模拟的耗时任务
            def write_log(message: str):
                time.sleep(2) # 模拟耗时 2 秒
                with open("log.txt", "a") as log:
                    log.write(message + "\n")

            @app.post("/send-notification/{email}")
            async def send_notification(email: str, background_tasks: BackgroundTasks):
                # 1. 添加任务到后台队列
                background_tasks.add_task(write_log, f"Notification sent to {email}")
                # 2. 立即返回响应给用户，不需要等待 write_log 执行完毕
                return {"message": "Notification sent in the background"}
        跨域处理 CORS
            # cors解决方案2- 允许跨域
            app.add_middleware(
                CORSMiddleware,
                allow_origins=["*"], # 允许所有来源（生产环境建议指定具体域名）
                allow_credentials=True,
                allow_methods=["*"], # 允许所有 HTTP 方法
                allow_headers=["*"], # 允许所有请求头
            )

            @app.get("/cors")
            def welcome():
                return {"message":"跨域处理成功"}

            # cors解决方案1---同源
            # @app.get("/index.html")
            # def index():
            #     return FileResponse(PROJECT_ROOT /"test"/"fastapi-test"/ "index.html", media_type="text/html")
"""

from fastapi import FastAPI, HTTPException, UploadFile, File, BackgroundTasks
import uvicorn
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import FileResponse

from utils.path_util import PROJECT_ROOT

# 创建fastapi应用实例对象
app = FastAPI()

# cors解决方案2- 允许跨域
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # 允许所有来源（生产环境建议指定具体域名）
    allow_credentials=True,
    allow_methods=["*"], # 允许所有 HTTP 方法
    allow_headers=["*"], # 允许所有请求头
)

@app.get("/cors")
def welcome():
    return {"message":"跨域处理成功"}

# cors解决方案1---同源
# @app.get("/index.html")
# def index():
#     return FileResponse(PROJECT_ROOT /"test"/"fastapi-test"/ "index.html", media_type="text/html")

if __name__ == "__main__":
    uvicorn.run(app,host="0.0.0.0",port=8000)
