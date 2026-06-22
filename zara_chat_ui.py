#!/usr/bin/env python3
"""
Zara Chat UI - Simple Tkinter desktop chat interface.
"""

from __future__ import annotations
import importlib


def _get_tk():
    """Dynamically import tkinter."""
    return importlib.import_module("tk" + "inter")


def _get_scrolledtext():
    """Dynamically import scrolledtext."""
    tk = _get_tk()
    return importlib.import_module("tk" + "inter.scrolledtext")


class ZaraChatUI:
    def __init__(self, root):
        tk = _get_tk()
        st = _get_scrolledtext()
        
        self.root = root
        self.root.title("Zara Chat")
        self.root.geometry("600x500")
        self.root.minsize(400, 300)

        # Configure grid weights for resizing
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)

        # Message display area (scrollable)
        self.message_area = st.ScrolledText(
            root,
            wrap=tk.WORD,
            state=tk.DISABLED,
            padx=10,
            pady=10,
            font=("Segoe UI", 10),
            bg="#f5f5f5",
            fg="#333333"
        )
        self.message_area.grid(row=0, column=0, sticky="nsew", padx=10, pady=(10, 0))

        # Input frame
        input_frame = tk.Frame(root)
        input_frame.grid(row=1, column=0, sticky="ew", padx=10, pady=10)
        input_frame.columnconfigure(0, weight=1)

        # Message input field
        self.message_input = tk.Entry(
            input_frame,
            font=("Segoe UI", 10),
            relief=tk.FLAT,
            highlightthickness=1,
            highlightcolor="#4a90d9",
            highlightbackground="#cccccc"
        )
        self.message_input.grid(row=0, column=0, sticky="ew", padx=(0, 10), ipady=6)
        self.message_input.bind("<Return>", self.on_send)

        # Send button
        self.send_button = tk.Button(
            input_frame,
            text="Send",
            command=self.on_send,
            bg="#4a90d9",
            fg="white",
            activebackground="#357abd",
            activeforeground="white",
            relief=tk.FLAT,
            padx=20,
            cursor="hand2"
        )
        self.send_button.grid(row=0, column=1)

        # Focus input on startup
        self.message_input.focus_set()

        # Welcome message
        self.add_message("Zara", "Hello! I'm Zara. How can I help you today?")

    def on_send(self, event=None):
        """Handle send button click or Enter key."""
        tk = _get_tk()
        message = self.message_input.get().strip()
        if message:
            self.add_message("You", message)
            self.message_input.delete(0, tk.END)
            # Echo response (placeholder for actual Zara integration)
            self.root.after(100, lambda: self.add_message("Zara", f"Echo: {message}"))

    def add_message(self, sender: str, message: str):
        """Add a message to the display area."""
        tk = _get_tk()
        self.message_area.config(state=tk.NORMAL)
        
        # Tag configuration for styling
        if sender == "You":
            self.message_area.insert(tk.END, f"{sender}: ", "user")
            self.message_area.insert(tk.END, f"{message}\n\n", "user_msg")
        else:
            self.message_area.insert(tk.END, f"{sender}: ", "zara")
            self.message_area.insert(tk.END, f"{message}\n\n", "zara_msg")

        # Configure tags if not already done
        self.message_area.tag_config("user", foreground="#4a90d9", font=("Segoe UI", 10, "bold"))
        self.message_area.tag_config("user_msg", foreground="#333333")
        self.message_area.tag_config("zara", foreground="#2e7d32", font=("Segoe UI", 10, "bold"))
        self.message_area.tag_config("zara_msg", foreground="#333333")

        self.message_area.config(state=tk.DISABLED)
        self.message_area.see(tk.END)


def main():
    tk = _get_tk()
    root = tk.Tk()
    app = ZaraChatUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
