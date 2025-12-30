"""
突发情况事件管理工具
提供图形界面来管理突发情况事件
"""

import json
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from datetime import datetime
import os

class EventManagerGUI:
    """事件管理图形界面"""
    
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("突发情况事件管理器")
        self.root.geometry("800x600")
        
        self.events = []
        self.current_file = None
        
        self.setup_ui()
        self.load_default_events()
    
    def setup_ui(self):
        """设置用户界面"""
        # 主框架
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # 工具栏
        toolbar = ttk.Frame(main_frame)
        toolbar.grid(row=0, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 10))
        
        ttk.Button(toolbar, text="新建事件", command=self.add_event).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(toolbar, text="编辑事件", command=self.edit_event).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(toolbar, text="删除事件", command=self.delete_event).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(toolbar, text="保存文件", command=self.save_events).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(toolbar, text="加载文件", command=self.load_events).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(toolbar, text="重新加载", command=self.reload_events).pack(side=tk.LEFT, padx=(0, 5))
        
        # 事件列表
        list_frame = ttk.LabelFrame(main_frame, text="事件列表", padding="5")
        list_frame.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(0, 10))
        
        # 创建Treeview
        columns = ("ID", "时间", "类型", "描述", "状态")
        self.tree = ttk.Treeview(list_frame, columns=columns, show="headings", height=15)
        
        # 设置列标题
        for col in columns:
            self.tree.heading(col, text=col)
            self.tree.column(col, width=120)
        
        # 滚动条
        scrollbar = ttk.Scrollbar(list_frame, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)
        
        self.tree.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        scrollbar.grid(row=0, column=1, sticky=(tk.N, tk.S))
        
        # 状态栏
        self.status_var = tk.StringVar()
        self.status_var.set("就绪")
        status_bar = ttk.Label(main_frame, textvariable=self.status_var, relief=tk.SUNKEN)
        status_bar.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E))
        
        # 配置网格权重
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(0, weight=1)
        main_frame.rowconfigure(1, weight=1)
        list_frame.columnconfigure(0, weight=1)
        list_frame.rowconfigure(0, weight=1)
    
    def load_default_events(self):
        """加载默认事件"""
        if os.path.exists("emergency_events.json"):
            self.load_events_file("emergency_events.json")
        else:
            self.events = []
            self.refresh_tree()
    
    def add_event(self):
        """添加新事件"""
        dialog = EventDialog(self.root, "添加事件")
        if dialog.result:
            self.events.append(dialog.result)
            self.refresh_tree()
            self.status_var.set("事件已添加")
    
    def edit_event(self):
        """编辑选中事件"""
        selection = self.tree.selection()
        if not selection:
            messagebox.showwarning("警告", "请先选择一个事件")
            return
        
        item = self.tree.item(selection[0])
        event_id = int(item['values'][0])
        
        # 找到对应的事件
        event = None
        for e in self.events:
            if e['id'] == event_id:
                event = e
                break
        
        if event:
            dialog = EventDialog(self.root, "编辑事件", event)
            if dialog.result:
                # 更新事件
                for i, e in enumerate(self.events):
                    if e['id'] == event_id:
                        self.events[i] = dialog.result
                        break
                self.refresh_tree()
                self.status_var.set("事件已更新")
    
    def delete_event(self):
        """删除选中事件"""
        selection = self.tree.selection()
        if not selection:
            messagebox.showwarning("警告", "请先选择一个事件")
            return
        
        if messagebox.askyesno("确认", "确定要删除选中的事件吗？"):
            item = self.tree.item(selection[0])
            event_id = int(item['values'][0])
            
            # 删除事件
            self.events = [e for e in self.events if e['id'] != event_id]
            self.refresh_tree()
            self.status_var.set("事件已删除")
    
    def save_events(self):
        """保存事件到文件"""
        filename = filedialog.asksaveasfilename(
            defaultextension=".json",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
        )
        
        if filename:
            try:
                data = {"events": self.events}
                with open(filename, 'w', encoding='utf-8') as f:
                    json.dump(data, f, indent=2, ensure_ascii=False)
                self.current_file = filename
                self.status_var.set(f"事件已保存到: {filename}")
            except Exception as e:
                messagebox.showerror("错误", f"保存失败: {e}")
    
    def load_events(self):
        """从文件加载事件"""
        filename = filedialog.askopenfilename(
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
        )
        
        if filename:
            self.load_events_file(filename)
    
    def load_events_file(self, filename):
        """加载事件文件"""
        try:
            with open(filename, 'r', encoding='utf-8') as f:
                data = json.load(f)
            self.events = data.get('events', [])
            self.current_file = filename
            self.refresh_tree()
            self.status_var.set(f"已加载: {filename}")
        except Exception as e:
            messagebox.showerror("错误", f"加载失败: {e}")
    
    def reload_events(self):
        """重新加载当前文件"""
        if self.current_file and os.path.exists(self.current_file):
            self.load_events_file(self.current_file)
        else:
            messagebox.showwarning("警告", "没有可重新加载的文件")
    
    def refresh_tree(self):
        """刷新事件列表"""
        # 清空现有项目
        for item in self.tree.get_children():
            self.tree.delete(item)
        
        # 添加事件
        for event in self.events:
            status = "已处理" if event.get('processed', False) else "待处理"
            self.tree.insert("", "end", values=(
                event['id'],
                event['timestamp'],
                event['type'],
                event['description'],
                status
            ))
    
    def run(self):
        """运行GUI"""
        self.root.mainloop()

class EventDialog:
    """事件编辑对话框"""
    
    def __init__(self, parent, title, event=None):
        self.result = None
        
        self.dialog = tk.Toplevel(parent)
        self.dialog.title(title)
        self.dialog.geometry("500x400")
        self.dialog.transient(parent)
        self.dialog.grab_set()
        
        # 居中显示
        self.dialog.geometry("+%d+%d" % (parent.winfo_rootx() + 50, parent.winfo_rooty() + 50))
        
        self.setup_ui(event)
    
    def setup_ui(self, event):
        """设置对话框界面"""
        main_frame = ttk.Frame(self.dialog, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # 基本信息
        ttk.Label(main_frame, text="事件ID:").grid(row=0, column=0, sticky=tk.W, pady=2)
        self.id_var = tk.StringVar(value=str(event['id']) if event else "")
        ttk.Entry(main_frame, textvariable=self.id_var).grid(row=0, column=1, sticky=(tk.W, tk.E), pady=2)
        
        ttk.Label(main_frame, text="时间戳:").grid(row=1, column=0, sticky=tk.W, pady=2)
        self.timestamp_var = tk.StringVar(value=str(event['timestamp']) if event else "0.0")
        ttk.Entry(main_frame, textvariable=self.timestamp_var).grid(row=1, column=1, sticky=(tk.W, tk.E), pady=2)
        
        ttk.Label(main_frame, text="事件类型:").grid(row=2, column=0, sticky=tk.W, pady=2)
        self.type_var = tk.StringVar(value=event['type'] if event else "machine_failure")
        type_combo = ttk.Combobox(main_frame, textvariable=self.type_var, state="readonly")
        type_combo['values'] = [
            "machine_failure", "machine_repair", "urgent_order", 
            "job_cancellation", "job_addition", "priority_change"
        ]
        type_combo.grid(row=2, column=1, sticky=(tk.W, tk.E), pady=2)
        
        ttk.Label(main_frame, text="描述:").grid(row=3, column=0, sticky=tk.W, pady=2)
        self.description_var = tk.StringVar(value=event['description'] if event else "")
        ttk.Entry(main_frame, textvariable=self.description_var).grid(row=3, column=1, sticky=(tk.W, tk.E), pady=2)
        
        ttk.Label(main_frame, text="持续时间:").grid(row=4, column=0, sticky=tk.W, pady=2)
        self.duration_var = tk.StringVar(value=str(event.get('duration', 0.0)) if event else "0.0")
        ttk.Entry(main_frame, textvariable=self.duration_var).grid(row=4, column=1, sticky=(tk.W, tk.E), pady=2)
        
        ttk.Label(main_frame, text="严重程度:").grid(row=5, column=0, sticky=tk.W, pady=2)
        self.severity_var = tk.StringVar(value=str(event.get('severity', 1.0)) if event else "1.0")
        ttk.Entry(main_frame, textvariable=self.severity_var).grid(row=5, column=1, sticky=(tk.W, tk.E), pady=2)
        
        # 参数设置
        ttk.Label(main_frame, text="参数 (JSON格式):").grid(row=6, column=0, sticky=(tk.W, tk.N), pady=2)
        self.parameters_text = tk.Text(main_frame, height=8, width=50)
        if event and 'parameters' in event:
            self.parameters_text.insert(tk.END, json.dumps(event['parameters'], indent=2, ensure_ascii=False))
        else:
            self.parameters_text.insert(tk.END, '{\n  "machine_id": 0\n}')
        self.parameters_text.grid(row=6, column=1, sticky=(tk.W, tk.E, tk.N, tk.S), pady=2)
        
        # 按钮
        button_frame = ttk.Frame(main_frame)
        button_frame.grid(row=7, column=0, columnspan=2, pady=10)
        
        ttk.Button(button_frame, text="确定", command=self.ok_clicked).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(button_frame, text="取消", command=self.cancel_clicked).pack(side=tk.LEFT)
        
        # 配置网格权重
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(6, weight=1)
    
    def ok_clicked(self):
        """确定按钮点击"""
        try:
            # 验证输入
            event_id = int(self.id_var.get())
            timestamp = float(self.timestamp_var.get())
            duration = float(self.duration_var.get())
            severity = float(self.severity_var.get())
            
            # 解析参数
            parameters = json.loads(self.parameters_text.get(1.0, tk.END))
            
            self.result = {
                'id': event_id,
                'timestamp': timestamp,
                'type': self.type_var.get(),
                'description': self.description_var.get(),
                'duration': duration,
                'severity': severity,
                'parameters': parameters
            }
            
            self.dialog.destroy()
            
        except ValueError as e:
            messagebox.showerror("错误", f"输入格式错误: {e}")
        except json.JSONDecodeError as e:
            messagebox.showerror("错误", f"参数JSON格式错误: {e}")
    
    def cancel_clicked(self):
        """取消按钮点击"""
        self.dialog.destroy()

def main():
    """主函数"""
    app = EventManagerGUI()
    app.run()

if __name__ == "__main__":
    main()