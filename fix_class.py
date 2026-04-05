import codecs

with codecs.open('My_DQN_training_web.py', 'r', 'utf-8') as f:
    text = f.read()

start_idx = text.find('class FlappyBirdWebEnv:')
end_idx = text.find('def preprocess_state(state, w, h):')

new_class = '''class FlappyBirdWebEnv:
    def __init__(self):
        print("开始创建 Edge 浏览器环境...")
        options = webdriver.EdgeOptions()
        options.add_argument('--disable-gpu')
        options.add_argument('--mute-audio')
        options.add_argument('--no-sandbox')
        options.add_argument('--disable-dev-shm-usage')
        options.add_experimental_option("excludeSwitches", ["enable-automation"])
        options.add_experimental_option('useAutomationExtension', False)
        
        options.page_load_strategy = 'eager' 

        self.driver = webdriver.Edge(options=options)
        self.driver.set_page_load_timeout(60) 
        self.driver.set_window_size(600, 800) # 限定尺寸确保画布比例一致
        
        try:
            print("正在连接游戏...");
            self.driver.get("https://flappybird.online/game")
        except Exception as e:
            print("页面加载超时或部分资源未加载完毕，尝试强制停止加载...")
            self.driver.execute_script("window.stop();")
        
        print("等待游戏网页加载...")
        time.sleep(4)
        self.inject_hook()
        
    def inject_hook(self):
        hook_script = """
        window.game_score = 0;
        window.is_game_over = false;
        
        const originalFillText = CanvasRenderingContext2D.prototype.fillText;
        CanvasRenderingContext2D.prototype.fillText = function(text, x, y, maxWidth) {
            if (!isNaN(parseInt(text))) {
                window.game_score = parseInt(text);
            }
            return originalFillText.apply(this, arguments);
        };
        """
        try:
            self.driver.execute_script(hook_script)
        except:
            pass

    def get_screen(self):
        try:
            b64_str = self.driver.execute_script(
                "const canvas = document.querySelector('canvas'); "
                "return canvas ? canvas.toDataURL('image/jpeg', 0.5).substring(23) : null;"
            )
            if not b64_str:
                return np.zeros((100, 100), dtype=np.uint8)
            img_bytes = base64.b64decode(b64_str)
            img_arr = np.frombuffer(img_bytes, dtype=np.uint8)
            img = cv2.imdecode(img_arr, cv2.IMREAD_GRAYSCALE)
            return img
        except:
            return np.zeros((100, 100), dtype=np.uint8)
            
    def get_score(self):
        try:
            score = self.driver.execute_script("return window.game_score;")
            return score if score is not None else 0
        except:
            return 0
        
    def take_action(self, action):
        if action == 1:
            try:
                js_click = """
                const canvas = document.querySelector('canvas');
                if (canvas) {
                    const rect = canvas.getBoundingClientRect();
                    const x = rect.left + rect.width * 0.5;
                    const y = rect.top + rect.height * 0.5;
                    const eventArgs = {clientX: x, clientY: y, bubbles: true, cancelable: true, view: window};
                    canvas.dispatchEvent(new MouseEvent('mousedown', eventArgs));
                    canvas.dispatchEvent(new MouseEvent('mouseup', eventArgs));
                }
                """
                self.driver.execute_script(js_click)
            except:
                pass
            
    def restart(self):
        try:
            self.driver.refresh()
            time.sleep(3) 
        except:
            self.driver.execute_script("window.stop();")
            time.sleep(1)

        self.inject_hook()
        time.sleep(1)
        
        try:
            js_click_start = """
            const canvas = document.querySelector('canvas');
            if (canvas) {
                const rect = canvas.getBoundingClientRect();
                const x = rect.left + rect.width * 0.5;
                const y = rect.top + rect.height * 0.78571;
                const eventArgs = {clientX: x, clientY: y, bubbles: true, cancelable: true, view: window};
                canvas.dispatchEvent(new MouseEvent('mousedown', eventArgs));
                canvas.dispatchEvent(new MouseEvent('mouseup', eventArgs));
            }
            """
            self.driver.execute_script(js_click_start)
            time.sleep(0.5)
        except:
            pass

'''

if start_idx != -1 and end_idx != -1:
    text = text[:start_idx] + new_class + text[end_idx:]
    with codecs.open('My_DQN_training_web.py', 'w', 'utf-8') as f:
        f.write(text)
    print('WebEnv class successfully fixed without breaking syntax.')
else:
    print('Failed to find class or preprocess_state.')
