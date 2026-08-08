import asyncio
import base64
import json
import os
import re
import time
from urllib.parse import urlparse

import aiohttp

import astrbot.api.message_components as Comp
from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent, MessageChain, filter
from astrbot.api.star import Context, Star, register
from astrbot.core.star.filter.command import GreedyStr


@register(
    "autogenimage",
    "Assistant",
    "检测AI返回内容中的生图标记[image:]，提取提示词并调用API发送照片",
    "1.0.0",
    "https://github.com/yourusername/astrbot_plugin_autogenimage",
)
class AutoGenImagePlugin(Star):
    def __init__(self, context: Context, config: dict = None):
        super().__init__(context)
        # Match [image:content] and the legacy Chinese marker.
        self.image_pattern = re.compile(
            r"\[(?:image:|生成图片[:：])(.*?)\]", re.DOTALL | re.IGNORECASE
        )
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

        logger.info(
            f"生图拦截插件已加载，当前模型：{self.config.get('model_name', 'dall-e-3')}"
        )
        if self.debug_mode:
            logger.info("====== 生图插件调试模式(Debug Mode) 已开启 ======")

    def _cleanup_text(self, text: str) -> str:
        """应用cleanup规则，清理无效字符"""
        if self.cleanup_pattern and text:
            return self.cleanup_pattern.sub("", text).strip()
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
                self.split_pattern = re.compile(f"([{''.join(escaped)}])")
            else:
                regex = seg_cfg.get("regex", ".*?[。？！~…]+|.+$")
                self.split_pattern = re.compile(regex)
                self.use_findall = True

            cleanup = seg_cfg.get("content_cleanup_rule", "")
            if cleanup:
                self.cleanup_pattern = re.compile(cleanup)

        except Exception as e:
            logger.warning(f"加载分段配置失败，使用默认: {e}")
            self.split_pattern = re.compile(r"([\$\n])")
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
                    before = seg[: image_match.start()].strip()
                    img_prompt = image_match.group(1).strip()
                    after = seg[image_match.end() :].strip()

                    # (1) 发送前面的文字
                    if before:
                        before = self._cleanup_text(before)
                        if before:
                            await event.send(event.plain_result(before))
                            await asyncio.sleep(0.3)

                    # (2) 发送图片
                    if img_prompt:
                        try:
                            logger.info(f"正在请求API生成图片，提示词: {img_prompt}")
                            # 调API拿图片URL
                            image_url = await self.generate_image(img_prompt)

                            if image_url:
                                # 【改动】将URL下载到本地文件夹，获取本地路径
                                local_path = await self._download_and_save_image(
                                    image_url
                                )

                                if local_path:
                                    img_chain = MessageChain()
                                    # 改用 fromFileSystem 发送本地文件
                                    img_chain.chain = [
                                        Comp.Image.fromFileSystem(local_path)
                                    ]
                                    await event.send(img_chain)
                                else:
                                    await event.send(
                                        event.plain_result(
                                            "[图片下载到本地失败，无法发送]"
                                        )
                                    )
                            else:
                                await event.send(
                                    event.plain_result("[图片生成失败，请检查API]")
                                )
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

    async def _download_and_save_image(self, url: str) -> str | None:
        """Download an image response and save it to the plugin cache.

        Args:
            url: Image URL or inline image data URL returned by the API.

        Returns:
            The local image path when saved successfully, otherwise None.
        """
        self._clear_old_images()
        file_path = os.path.join(self.image_dir, f"temp_{int(time.time())}.png")
        safe_url = "inline image data"

        try:
            if url.startswith("data:image"):
                _, encoded = url.split(",", 1)
                image_data = base64.b64decode(encoded)
                with open(file_path, "wb") as f:
                    f.write(image_data)
                if self.debug_mode:
                    logger.info(f"[DEBUG] Saved inline image data: {file_path}")
                return file_path

            image_host = urlparse(url).netloc
            api_host = urlparse(self.config.get("api_url", "")).netloc
            download_headers = {}
            api_key = self.config.get("api_key", "")
            if api_key and image_host and image_host == api_host:
                download_headers["Authorization"] = f"Bearer {api_key}"

            download_timeout = self.config.get("api_timeout", 180)
            parsed_url = urlparse(url)
            safe_url = parsed_url._replace(
                query="<redacted>" if parsed_url.query else ""
            ).geturl()
            if self.debug_mode:
                logger.info(
                    "[DEBUG] Downloading image: "
                    f"url={safe_url}, authenticated={bool(download_headers)}, "
                    f"timeout={download_timeout}s"
                )

            async with aiohttp.ClientSession() as session:
                async with session.get(
                    url,
                    headers=download_headers,
                    timeout=download_timeout,
                ) as resp:
                    content_type = resp.headers.get("Content-Type", "").lower()
                    if resp.status == 200 and content_type.startswith(
                        ("image/", "application/octet-stream")
                    ):
                        image_data = await resp.read()
                        with open(file_path, "wb") as f:
                            f.write(image_data)
                        if self.debug_mode:
                            logger.info(
                                f"[DEBUG] Image downloaded successfully: {file_path}"
                            )
                        return file_path

                    response_body = (await resp.text(errors="replace"))[:1000]
                    logger.error(
                        "Image download failed: "
                        f"status={resp.status}, "
                        f"content_type={content_type or 'unknown'}, "
                        f"url={safe_url}, body={response_body!r}"
                    )
                    return None
        except Exception as e:
            logger.error(
                "Image save failed: "
                f"exception_type={type(e).__name__}, detail={e!r}, url={safe_url}",
                exc_info=True,
            )
            return None

    @filter.command("imagetest")
    async def image_test(self, event: AstrMessageEvent):
        """测试当前生图接口配置是否可用"""
        test_prompt = "一只橘猫坐在窗边，柔和的自然光，真实摄影风格"
        logger.info(f"开始执行生图测试，测试提示词: {test_prompt}")

        image_url = await self.generate_image(test_prompt)
        if not image_url:
            yield event.plain_result(
                "生图测试失败：接口未返回可用图片，请查看 AstrBot 日志。"
            )
            return

        local_path = await self._download_and_save_image(image_url)
        if not local_path:
            yield event.plain_result(
                "生图测试失败：接口已返回图片，但保存图片失败，请查看 AstrBot 日志。"
            )
            return

        yield event.chain_result([Comp.Image.fromFileSystem(local_path)])

    @filter.command("image")
    async def generate_image_from_command(
        self,
        event: AstrMessageEvent,
        prompt: GreedyStr = "",
    ):
        """Generate an image directly from a user command.

        Args:
            event: The event that invoked the command.
            prompt: The complete image description after `/image`.

        Yields:
            The generated image or a concise failure message.
        """
        prompt = prompt.strip()
        if not prompt:
            yield event.plain_result("Usage: /image <image prompt>")
            return

        logger.info(f"Generating image from direct command: {prompt}")
        image_url = await self.generate_image(prompt)
        if not image_url:
            yield event.plain_result(
                "Image generation failed. Check the AstrBot logs for details."
            )
            return

        local_path = await self._download_and_save_image(image_url)
        if not local_path:
            yield event.plain_result(
                "The API generated an image, but AstrBot could not download it. "
                "Check the AstrBot logs for details."
            )
            return

        yield event.chain_result([Comp.Image.fromFileSystem(local_path)])

    @staticmethod
    def _as_image_data_url(encoded: str, mime_type: str = "image/png") -> str:
        """将确认过的原始 Base64 图片转换为 data URL。"""
        if not isinstance(encoded, str):
            return ""

        compact = re.sub(r"\s+", "", encoded)
        if len(compact) < 64 or not re.fullmatch(r"[A-Za-z0-9+/=_-]+", compact):
            return ""

        try:
            padded = compact + "=" * (-len(compact) % 4)
            image_bytes = base64.b64decode(padded, altchars=b"-_", validate=False)
        except Exception:
            return ""

        known_image = (
            image_bytes.startswith(b"\x89PNG\r\n\x1a\n")
            or image_bytes.startswith(b"\xff\xd8\xff")
            or image_bytes.startswith((b"GIF87a", b"GIF89a"))
            or (
                len(image_bytes) >= 12
                and image_bytes.startswith(b"RIFF")
                and image_bytes[8:12] == b"WEBP"
            )
            or image_bytes.lstrip().startswith(b"<svg")
        )
        if not known_image:
            return ""

        safe_mime = mime_type if str(mime_type).startswith("image/") else "image/png"
        return f"data:{safe_mime};base64,{compact}"

    def _extract_image_from_text(self, text: str) -> str:
        """从文本、Markdown 或 JSON 字符串中提取图片 URL/Base64。"""
        if not isinstance(text, str):
            return ""

        stripped = text.strip()
        if not stripped:
            return ""

        if (stripped.startswith("{") and stripped.endswith("}")) or (
            stripped.startswith("[") and stripped.endswith("]")
        ):
            try:
                image = self._extract_image_value(json.loads(stripped))
                if image:
                    return image
            except (TypeError, ValueError, json.JSONDecodeError):
                pass

        data_url_match = re.search(
            r"(data:image/[A-Za-z0-9.+-]+;base64,[A-Za-z0-9+/=_-]+)",
            stripped,
            re.IGNORECASE,
        )
        if data_url_match:
            return data_url_match.group(1)

        markdown_match = re.search(
            r"!\[[^\]]*\]\((https?://[^\s<>'\"]+)\)",
            stripped,
            re.IGNORECASE,
        )
        if markdown_match:
            return markdown_match.group(1).rstrip(".,;")

        url_match = re.search(
            r"(https?://[^\s<>'\"]+)",
            stripped,
            re.IGNORECASE,
        )
        if url_match:
            return url_match.group(1).rstrip(").,;]}")

        return self._as_image_data_url(stripped)

    def _extract_image_value(self, value, mime_type: str = "image/png") -> str:
        """兼容提取常见中转站返回的 URL、b64_json 和内联图片结构。"""
        if isinstance(value, str):
            return self._extract_image_from_text(value)

        if isinstance(value, list):
            for item in value:
                image = self._extract_image_value(item, mime_type)
                if image:
                    return image
            return ""

        if not isinstance(value, dict):
            return ""

        detected_mime = (
            value.get("mime_type")
            or value.get("mimeType")
            or value.get("media_type")
            or mime_type
        )

        for key in ("url", "image_url", "imageUrl"):
            if key in value:
                image = self._extract_image_value(value[key], detected_mime)
                if image:
                    return image

        for key in ("b64_json", "base64", "b64"):
            image = self._as_image_data_url(value.get(key), detected_mime)
            if image:
                return image

        for key in ("inline_data", "inlineData"):
            inline_data = value.get(key)
            if isinstance(inline_data, dict):
                inline_mime = (
                    inline_data.get("mime_type")
                    or inline_data.get("mimeType")
                    or detected_mime
                )
                image = self._as_image_data_url(
                    inline_data.get("data", ""),
                    inline_mime,
                )
                if image:
                    return image

        for key in (
            "image",
            "images",
            "content",
            "parts",
            "data",
            "output",
            "choices",
            "candidates",
            "message",
            "result",
        ):
            if key in value:
                image = self._extract_image_value(value[key], detected_mime)
                if image:
                    return image

        return ""

    @staticmethod
    def _alternate_image_endpoint(api_url: str, target: str) -> str:
        """在常见 OpenAI 兼容端点之间切换，保留域名和查询参数。"""
        if target == "images":
            return re.sub(
                r"chat/completions(?=/?(?:\?|$))",
                "images/generations",
                api_url,
                flags=re.IGNORECASE,
            )
        return re.sub(
            r"images/generations(?=/?(?:\?|$))",
            "chat/completions",
            api_url,
            flags=re.IGNORECASE,
        )

    def _build_image_request_attempts(
        self,
        api_url: str,
        model_name: str,
        final_prompt: str,
    ):
        """按原配置优先，构造少量常见中转站兼容请求。"""
        requested_size = str(self.config.get("image_size") or "768x1024")
        requested_size = requested_size.strip().lower()
        image_size = {
            "3:4": "768x1024",
            "9:16": "576x1024",
        }.get(requested_size, requested_size)

        chat_payload = {
            "model": model_name,
            "messages": [{"role": "user", "content": final_prompt}],
        }
        chat_modalities_payload = {
            **chat_payload,
            "modalities": ["text", "image"],
        }
        chat_payload["size"] = image_size
        chat_modalities_payload["size"] = image_size
        images_payload = {
            "model": model_name,
            "prompt": final_prompt,
            "size": image_size,
            "response_format": "url",
        }
        images_minimal_payload = {
            "model": model_name,
            "prompt": final_prompt,
            "size": image_size,
        }

        is_chat_completions = "chat/completions" in api_url.lower()
        is_images_generations = "images/generations" in api_url.lower()
        attempts = []

        if is_chat_completions:
            images_url = self._alternate_image_endpoint(api_url, "images")
            if images_url != api_url:
                attempts.extend(
                    [
                        ("images-generations", images_url, images_payload),
                        (
                            "images-generations-minimal",
                            images_url,
                            images_minimal_payload,
                        ),
                    ]
                )
            attempts.extend(
                [
                    ("chat-completions", api_url, chat_payload),
                    (
                        "chat-completions-modalities",
                        api_url,
                        chat_modalities_payload,
                    ),
                ]
            )
        else:
            attempts.extend(
                [
                    ("images-generations", api_url, images_payload),
                    (
                        "images-generations-minimal",
                        api_url,
                        images_minimal_payload,
                    ),
                ]
            )
            if is_images_generations:
                chat_url = self._alternate_image_endpoint(api_url, "chat")
                if chat_url != api_url:
                    attempts.extend(
                        [
                            ("chat-completions", chat_url, chat_payload),
                            (
                                "chat-completions-modalities",
                                chat_url,
                                chat_modalities_payload,
                            ),
                        ]
                    )

        return attempts

    async def generate_image(self, ai_prompt: str) -> str:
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

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        attempts = self._build_image_request_attempts(
            api_url,
            model_name,
            final_prompt,
        )

        if self.debug_mode:
            logger.info("[DEBUG] === 开始请求生图API ===")
            logger.info(f"[DEBUG] 请求URL: {api_url}")

        retryable_statuses = {400, 404, 405, 415, 422}
        last_error = "接口未返回错误详情"
        attempted_count = 0

        try:
            async with aiohttp.ClientSession() as session:
                for index, (request_type, request_url, payload) in enumerate(
                    attempts,
                    start=1,
                ):
                    attempted_count = index
                    if self.debug_mode:
                        logger.info(
                            f"[DEBUG] 兼容请求 {index}/{len(attempts)}: "
                            f"{request_type} -> {request_url}"
                        )

                    async with session.post(
                        request_url,
                        headers=headers,
                        json=payload,
                        timeout=timeout_sec,
                    ) as resp:
                        content_type = resp.headers.get("Content-Type", "").lower()

                        is_raw_image = content_type.startswith(
                            ("image/", "application/octet-stream")
                        )
                        if 200 <= resp.status < 300 and is_raw_image:
                            image_bytes = await resp.read()
                            encoded = base64.b64encode(image_bytes).decode("ascii")
                            mime_type = content_type.split(";", 1)[0]
                            image = self._as_image_data_url(encoded, mime_type)
                            if image:
                                return image

                        response_text = await resp.text()
                        if self.debug_mode:
                            logger.info(f"[DEBUG] API HTTP状态码: {resp.status}")

                        if 200 <= resp.status < 300:
                            try:
                                response_data = json.loads(response_text)
                            except (TypeError, ValueError, json.JSONDecodeError):
                                response_data = response_text

                            image = self._extract_image_value(response_data)
                            if image:
                                if self.debug_mode:
                                    if image.startswith("data:image"):
                                        logger.info(
                                            "[DEBUG] Received inline image data: "
                                            f"length={len(image)}"
                                        )
                                    else:
                                        parsed_url = urlparse(image)
                                        safe_url = parsed_url._replace(
                                            query=(
                                                "<redacted>" if parsed_url.query else ""
                                            )
                                        ).geturl()
                                        logger.info(
                                            f"[DEBUG] Received image URL: {safe_url}"
                                        )
                                return image

                            last_error = (
                                f"{request_type} 返回成功，但响应中没有可识别的"
                                "图片 URL 或 Base64 数据"
                            )
                            if self.debug_mode:
                                logger.warning(f"[DEBUG] {last_error}")
                            continue

                        error_text = response_text[:1000]
                        last_error = f"{request_type} HTTP {resp.status}: {error_text}"
                        if self.debug_mode:
                            logger.warning(f"[DEBUG] {last_error}")

                        if resp.status not in retryable_statuses:
                            break

            logger.error(
                f"生图接口调用失败，已尝试 {attempted_count} 种兼容格式；"
                f"最后结果: {last_error}"
            )
            return None
        except Exception as e:
            logger.error(f"网络请求错误: {e}")
            return None
