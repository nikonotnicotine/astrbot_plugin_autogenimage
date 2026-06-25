import os
import re
import json
import time
import asyncio
import aiohttp
import base64
from astrbot.api.event import filter, AstrMessageEvent, MessageChain
from astrbot.api.star import Context, Star, register
from astrbot.api import logger
import astrbot.api.message_components as Comp
from typing import List

@register(
    "autogenimage",
    "Assistant",
    "检测AI返回内容中的生图标记[生成图片:]，提取提示词并调用API发送照片",
    "1.0.0",
    "https://github.com/yourusername/astrbot_plugin_autogenimage"
)
class AutoGenImagePlugin(Star):
    def __init__(self, context: Context, config: dict = None): 
        super().__init__(context)
        # 正则匹配 [生成图片:内容] 或 [生成图片：内容]
        self.image_pattern = re.compile(r'\[生成图片[:：](.*?)\](?:\[参考图[:：]?(\d+)\])?', re.DOTALL)
        self.split_pattern = None
        self.cleanup_pattern = None
        self.use_findall = False
        
        # 直接接收框架传过来的配置字典！
        self.config = config or {}
        
        # 直接获取 debug_mode
        self.debug_mode = self.config.get("debug_mode", False)
        
        # 加载分段配置
        self._load_segmented_config()
        # 初始化图片保存的目录
        self.image_dir = os.path.join(os.path.dirname(__file__), "images")
        if not os.path.exists(self.image_dir):
            os.makedirs(self.image_dir)
            logger.info(f"已创建本地图片临时文件夹：{self.image_dir}")
        
        logger.info(f"生图拦截插件已加载，当前模型：{self.config.get('model_name', 'dall-e-3')}")
        if self.debug_mode:
            logger.info("====== 生图插件调试模式(Debug Mode) 已开启 ======")

    def _cleanup_text(self, text: str) -> str:
        """应用cleanup规则，清理无效字符"""
        if self.cleanup_pattern and text:
            return self.cleanup_pattern.sub('', text).strip()
        return text

    def _load_segmented_config(self):
        """从AstrBot配置读取分段规则"""
        try:
            config = self.context.get_config()
            seg_cfg = config.get("platform_settings", {}).get("segmented_reply", {})

            split_mode = seg_cfg.get("split_mode", "regex")
            if split_mode == "words":
                words = seg_cfg.get("split_words", ["。", "？", "！", "~", "…"])
                escaped = [re.escape(w) for w in words]
                self.split_pattern = re.compile(f'([{"".join(escaped)}])')
            else:
                regex = seg_cfg.get("regex", ".*?[。？！~…]+|.+$")
                self.split_pattern = re.compile(regex)
                self.use_findall = True

            cleanup = seg_cfg.get("content_cleanup_rule", "")
            if cleanup:
                self.cleanup_pattern = re.compile(cleanup)

        except Exception as e:
            logger.warning(f"加载分段配置失败，使用默认: {e}")
            self.split_pattern = re.compile(r'([\$\n])')
            self.use_findall = False

    def _clear_old_images(self):
        """清理上一张图片，防止占用服务器空间"""
        try:
            for filename in os.listdir(self.image_dir):
                file_path = os.path.join(self.image_dir, filename)
                if os.path.isfile(file_path):
                    os.remove(file_path)
            if self.debug_mode:
                logger.info("[DEBUG] 已清理旧的临时图片文件。")
        except Exception as e:
            logger.error(f"清理旧图片文件失败: {e}")

    async def _download_and_save_image(self, url: str) -> str:
        """下载图片并保存到本地指定文件夹"""
        # 下载前先清空文件夹
        self._clear_old_images()

        # 生成新的临时文件名（使用时间戳确保不冲突）
        file_path = os.path.join(self.image_dir, f"temp_{int(time.time())}.png")
        
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(url, timeout=60) as resp:
                    if resp.status == 200:
                        image_data = await resp.read()
                        with open(file_path, "wb") as f:
                            f.write(image_data)
                        if self.debug_mode:
                            logger.info(f"[DEBUG] 图片已成功下载到本地: {file_path}")
                        return file_path
                    else:
                        logger.error(f"下载图片失败，状态码: {resp.status}")
                        return None
        except Exception as e:
            logger.error(f"下载图片时发生异常: {e}")
            return None

    @filter.on_decorating_result(priority=100)
    async def process_image_markers(self, event: AstrMessageEvent):
        """在发送消息前检测并处理生图标记"""
        try:
            result = event.get_result()
            if not result or not result.chain:
                return

            full_text = ""
            non_text_components = []

            for component in result.chain:
                if isinstance(component, Comp.Plain):
                    full_text += component.text
                else:
                    non_text_components.append(component)

            if not self.image_pattern.search(full_text):
                return

            logger.info(f"检测到生图标记，开始处理：{full_text[:100]}...")

            if self.debug_mode:
                logger.info(f"[DEBUG] 截获的原始文本: {full_text}")

            if self.use_findall:
                segments = self.split_pattern.findall(full_text)
            else:
                segments = self.split_pattern.split(full_text)
            segments = [s.strip() for s in segments if s.strip()]

            if self.debug_mode:
                logger.info(f"[DEBUG] 文本分段结果: {segments}")

            for i, seg in enumerate(segments):
                seg = seg.strip()
                if not seg:
                    continue

                image_match = self.image_pattern.search(seg)
                
                if image_match:
                    before = seg[:image_match.start()].strip()
                    img_prompt = image_match.group(1).strip()
                    ref_num = image_match.group(2) 
                    after = seg[image_match.end():].strip()

                    # (1) 发送前面的文字
                    if before:
                        before = self._cleanup_text(before)
                        if before:
                            await event.send(event.plain_result(before))
                            await asyncio.sleep(0.3)

                    # (2) 发送图片
                    if img_prompt:
                        try:
                            logger.info(f"正在请求API生成图片，提示词: {img_prompt}" + (f"，参考图编号: {ref_num}" if ref_num else ""))
                            # 调API拿图片URL（传入参考图编号）
                            image_url = await self.generate_image(img_prompt, ref_num)                            
                            if image_url:
                                # 【改动】将URL下载到本地文件夹，获取本地路径
                                local_path = await self._download_and_save_image(image_url)
                                
                                if local_path:
                                    img_chain = MessageChain()
                                    # 改用 fromFileSystem 发送本地文件
                                    img_chain.chain = [Comp.Image.fromFileSystem(local_path)]
                                    await event.send(img_chain)
                                else:
                                    await event.send(event.plain_result(f"[图片下载到本地失败，无法发送]"))
                            else:
                                await event.send(event.plain_result(f"[图片生成失败，请检查API]"))
                        except Exception as e:
                            logger.error(f"处理并发送图片出错：{e}")
                            await event.send(event.plain_result("[图片生成发生异常]"))
                        await asyncio.sleep(0.3)

                    # (3) 发送后面的文字
                    if after:
                        after = self._cleanup_text(after)
                        if after:
                            await event.send(event.plain_result(after))
                            await asyncio.sleep(0.3)
                else:
                    seg = self._cleanup_text(seg)
                    if seg:
                        await event.send(event.plain_result(seg))
                        await asyncio.sleep(0.3)

            for comp in non_text_components:
                try:
                    non_text_chain = MessageChain()
                    non_text_chain.chain = [comp]
                    await event.send(non_text_chain)
                    await asyncio.sleep(0.3)
                except Exception as e:
                    logger.error(f"发送非文本组件失败: {e}")

            result.chain = []
            logger.info("✓ 生图处理完成并发送完毕")

        except Exception as e:
            logger.error(f"处理生图标记时发生错误：{e}", exc_info=True)


    async def _download_and_save_image(self, url: str) -> str:
        """下载图片或解析Base64并保存到本地指定文件夹"""
        self._clear_old_images()
        file_path = os.path.join(self.image_dir, f"temp_{int(time.time())}.png")
        
        try:
            # 【新增处理】如果返回的是 Base64 格式的图片数据
            if url.startswith("data:image"):
                # 分离 data:image/jpeg;base64, 和 后面的实际数据
                header, encoded = url.split(",", 1)
                image_data = base64.b64decode(encoded)
                with open(file_path, "wb") as f:
                    f.write(image_data)
                if self.debug_mode:
                    logger.info(f"[DEBUG] Base64 图片解析成功并保存到本地: {file_path}")
                return file_path

            # 【原有处理】如果是正常的 http 链接，去下载它
            async with aiohttp.ClientSession() as session:
                async with session.get(url, timeout=60) as resp:
                    if resp.status == 200:
                        image_data = await resp.read()
                        with open(file_path, "wb") as f:
                            f.write(image_data)
                        if self.debug_mode:
                            logger.info(f"[DEBUG] 图片已成功下载到本地: {file_path}")
                        return file_path
                    else:
                        logger.error(f"下载图片失败，状态码: {resp.status}")
                        return None
        except Exception as e:
            logger.error(f"保存图片时发生异常: {e}")
            return None

    async def generate_image(self, ai_prompt: str, ref_num: str = None) -> str:
        """负责发包给生图 API 并获取图片的函数"""
        api_url = self.config.get("api_url", "")
        api_key = self.config.get("api_key", "")
        model_name = self.config.get("model_name", "dall-e-3")
        base_pos = self.config.get("base_positive_prompt", "")
        timeout_sec = self.config.get("api_timeout", 180)

        if not api_url:
            logger.error("[容错拦截] 生图失败：未配置 API_URL！")
            return None
            
        if not api_key:
            logger.error("[容错拦截] 生图失败：未配置 API_KEY！")
            return None

        final_prompt = f"{base_pos}\n\n具体画面描述：{ai_prompt}"

        # 【新增】读取参考图逻辑
        ref_base64 = None
        if ref_num:
            ref_dir = self.config.get("ref_image_dir", "")
            if ref_dir and os.path.exists(ref_dir):
                for ext in [".jpg", ".png", ".jpeg"]:
                    img_path = os.path.join(ref_dir, f"参考图{ref_num}{ext}")
                    if os.path.exists(img_path):
                        try:
                            with open(img_path, "rb") as f:
                                ref_base64 = base64.b64encode(f.read()).decode('utf-8')
                            logger.info(f"成功读取参考图: {img_path}")
                        except Exception as e:
                            logger.error(f"读取参考图失败: {e}")
                        break
                if not ref_base64:
                    logger.warning(f"未能在文件夹找到 参考图{ref_num} 的 jpg/png 文件")

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
        
        is_chat_completions = "chat/completions" in api_url
        
        if is_chat_completions:
            if ref_base64:
                # 【新增】携带参考图片的图生图 Payload
                payload = {
                    "model": model_name,
                    "messages": [{"role": "user", "content": [
                        {"type": "text", "text": final_prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{ref_base64}"}}
                    ]}]
                }
            else:
                # 原本文生图 Payload
                payload = {
                    "model": model_name,
                    "messages": [{"role": "user", "content": final_prompt}]
                }
        else:
            payload = {
                "model": model_name,
                "prompt": final_prompt,
                "size": "1024x1024" 
            }

        if self.debug_mode:
            logger.info(f"[DEBUG] === 开始请求生图API ===")

        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(api_url, headers=headers, json=payload, timeout=timeout_sec) as resp:
                    if self.debug_mode:
                        logger.info(f"[DEBUG] API HTTP状态码: {resp.status}")
                        
                    if resp.status == 200:
                        data = await resp.json()
                        
                        if is_chat_completions:
                            message = data.get("choices", [{}])[0].get("message", {})
                            
                            # 1. 尝试从中转站特殊的 images 数组提取 base64 或 URL
                            images_arr = message.get("images", [])
                            if isinstance(images_arr, list) and len(images_arr) > 0:
                                return images_arr[0].get("image_url", {}).get("url", "")
                            
                            # 2. 尝试从传统的 content 文本中提取 http URL
                            content = message.get("content")
                            if content and isinstance(content, str):
                                url_match = re.search(r'(https?://[^\s\)]+)', content)
                                if url_match:
                                    return url_match.group(1)
                            
                            logger.error(f"未能在模型回复中找到图片数据: {json.dumps(message, ensure_ascii=False)}")
                            return None
                        else:
                            # 标准 DALL-E 接口的解析
                            return data["data"][0]["url"]
                    else:
                        error_text = await resp.text()
                        logger.error(f"生图接口报错: {error_text}")
                        return None
        except Exception as e:
            logger.error(f"网络请求错误: {e}")
            return None