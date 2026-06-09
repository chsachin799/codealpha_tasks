import tkinter as tk
from tkinter import ttk, messagebox
import re
import sys

# Try importing sklearn
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
except ImportError as e:
    messagebox.showerror(
        "Dependency Error",
        f"Missing package: {e.name}\nPlease install scikit-learn: pip install scikit-learn"
    )

# Rich FAQ Dataset (Questions and Detailed Answers)
FAQ_DATA = [
    {
        "category": "Shipping & Delivery",
        "question": "How can I track my order?",
        "answer": "You can track your order by clicking on the 'Order History' section in your account dashboard. Additionally, once your order is shipped, we will send you an email containing a direct tracking link and a tracking number."
    },
    {
        "category": "Returns & Refunds",
        "question": "What is your return policy?",
        "answer": "We offer a 30-day return policy for most unused, undamaged items in their original packaging. You can initiate a return directly from the 'Returns' section of your account or contact support for assistance. Return shipping fees are covered by us for items that are defective or incorrect."
    },
    {
        "category": "Shipping & Delivery",
        "question": "How long does shipping take?",
        "answer": "Standard shipping typically takes 3-5 business days. Express shipping takes 1-2 business days. International delivery can take anywhere between 7-14 business days, depending on customs clearance and your location."
    },
    {
        "category": "Payments & Billing",
        "question": "What payment methods do you accept?",
        "answer": "We accept all major credit cards (Visa, MasterCard, American Express, Discover), PayPal, Apple Pay, Google Pay, and bank wire transfers."
    },
    {
        "category": "Order Status & Cancel",
        "question": "How do I cancel my order?",
        "answer": "Orders can be cancelled within 1 hour of placement. Go to your 'Orders' page, find the order, and click 'Cancel'. If the order has already entered processing or has shipped, cancellation is not possible, and you will need to return the item instead."
    },
    {
        "category": "Shipping & Delivery",
        "question": "Can I change my shipping address?",
        "answer": "If your order has not been shipped, you can update your shipping address by contacting our support team immediately. Once an order is handed to the courier, we cannot change the destination."
    },
    {
        "category": "Quality Issues",
        "question": "What should I do if my item is damaged?",
        "answer": "We are very sorry to hear that. Please email support within 48 hours of delivery with photos of the damaged item and its packaging. We will send a replacement free of charge or issue a full refund."
    },
    {
        "category": "Shipping & Delivery",
        "question": "Do you ship internationally?",
        "answer": "Yes, we ship to over 80 countries worldwide. Shipping fees and delivery times vary by destination and will be calculated at checkout. Please note that customs duties and taxes may be applied by your country's customs office."
    },
    {
        "category": "Account Support",
        "question": "How do I reset my password?",
        "answer": "Click on the 'Forgot Password' link on the Login page. Enter your registered email address, and we will send you a secure link to reset your password. The link is valid for 24 hours."
    },
    {
        "category": "Contact",
        "question": "How do I contact customer support?",
        "answer": "You can reach our customer support team 24/7 via the live chat on our website, email us at support@example.com, or call us toll-free at 1-800-555-0199."
    },
    {
        "category": "Payments & Billing",
        "question": "Is my payment information secure?",
        "answer": "Absolutely. We use industry-standard SSL encryption to protect all your sensitive financial details. We comply with Payment Card Industry Data Security Standards (PCI DSS), and we never store your full credit card credentials on our servers."
    },
    {
        "category": "Returns & Refunds",
        "question": "Are returns free?",
        "answer": "Yes, returns are completely free if you use our prepaid shipping label. Simply print the label from your account portal, attach it to your packaging, and drop it off at your nearest shipping facility."
    },
    {
        "category": "Returns & Refunds",
        "question": "Can I exchange an item?",
        "answer": "Yes, we support exchanges for different sizes or colors within 30 days of delivery. The fastest way to exchange is to initiate a return for your original order and place a new order for the desired item."
    },
    {
        "category": "Warranty",
        "question": "What is your warranty policy?",
        "answer": "Most of our electronic products come with a 1-year manufacturer warranty covering hardware defects. Accessories and consumable parts have a 90-day warranty. Please refer to the specific product details page or contact support for warranty claims."
    },
    {
        "category": "Returns & Refunds",
        "question": "Where is my refund?",
        "answer": "Refunds are processed within 3-5 business days after we receive and inspect your returned package. Once processed, it can take an additional 3-10 business days for the funds to appear on your original payment method, depending on your bank."
    }
]

# Extract questions and answers
QUESTIONS = [item["question"] for item in FAQ_DATA]
ANSWERS = [item["answer"] for item in FAQ_DATA]

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    return text

# Train TF-IDF Vectorizer
vectorizer = TfidfVectorizer(preprocessor=clean_text)
tfidf_matrix = vectorizer.fit_transform(QUESTIONS)

# Scrollable Frame for Chat Bubbles
class ScrollableFrame(tk.Frame):
    def __init__(self, container, *args, **kwargs):
        super().__init__(container, *args, **kwargs)
        self.canvas = tk.Canvas(self, borderwidth=0, highlightthickness=0, bg="#1e222b")
        self.scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.scrollable_frame = tk.Frame(self.canvas, bg="#1e222b")
        
        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: self.canvas.configure(
                scrollregion=self.canvas.bbox("all")
            )
        )
        
        self.canvas_window = self.canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        
        self.canvas.bind('<Configure>', self._on_canvas_configure)
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        
        self.canvas.pack(side="left", fill="both", expand=True)
        self.scrollbar.pack(side="right", fill="y")
        
        # Handle Mousewheel scrolling
        self.canvas.bind_all("<MouseWheel>", self._on_mousewheel)

    def _on_canvas_configure(self, event):
        self.canvas.itemconfig(self.canvas_window, width=event.width)
        
    def _on_mousewheel(self, event):
        self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

class ChatBubble(tk.Frame):
    def __init__(self, parent, text, sender, *args, **kwargs):
        super().__init__(parent, bg="#1e222b", *args, **kwargs)
        
        if sender == "user":
            bg_color = "#528bff"
            fg_color = "#ffffff"
            align = "e"
            padx_outer = (60, 15)
        else:
            bg_color = "#282c34"
            fg_color = "#abb2bf"
            align = "w"
            padx_outer = (15, 60)
            
        bubble_frame = tk.Frame(self, bg=bg_color, bd=0)
        bubble_frame.pack(anchor=align, padx=padx_outer, pady=6)
        
        # Display Sender Name
        sender_lbl = tk.Label(
            bubble_frame,
            text="You" if sender == "user" else "Support Bot",
            bg=bg_color,
            fg="#528bff" if sender == "user" else "#61afef",
            font=("Segoe UI", 8, "bold")
        )
        sender_lbl.pack(anchor="w", padx=10, pady=(4, 0))
        
        # Use Message widget for automatic text wrapping
        msg = tk.Message(
            bubble_frame, 
            text=text, 
            bg=bg_color, 
            fg=fg_color, 
            font=("Segoe UI", 10),
            width=450,
            justify="left"
        )
        msg.pack(padx=10, pady=(2, 6))

class ChatbotApp:
    def __init__(self, root):
        self.root = root
        self.root.title("E-Commerce FAQ Support Chatbot")
        self.root.geometry("600x700")
        self.root.configure(bg="#1e222b")
        self.root.minsize(450, 500)
        
        self.create_widgets()
        
        # Initial greeting
        self.bot_reply("Hello! I am your Support Assistant. How can I help you today? You can ask me questions about shipping, tracking, payments, or returns.")
        
    def create_widgets(self):
        # Header bar
        header = tk.Frame(self.root, bg="#21252b", pady=15)
        header.pack(fill=tk.X)
        
        tk.Label(
            header, 
            text="💬 CUSTOMER SUPPORT CHATBOT", 
            font=("Segoe UI", 12, "bold"), 
            fg="#528bff", 
            bg="#21252b"
        )
        header.pack()
        
        # Chat area
        self.chat_container = ScrollableFrame(self.root)
        self.chat_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Quick reply options frame (Chips)
        self.chips_frame = tk.Frame(self.root, bg="#1e222b", pady=5)
        self.chips_frame.pack(fill=tk.X, padx=15)
        
        chips_title = tk.Label(
            self.chips_frame, 
            text="Suggested Questions:", 
            fg="#abb2bf", 
            bg="#1e222b", 
            font=("Segoe UI", 9, "bold")
        )
        chips_title.pack(anchor="w", pady=(0, 5))
        
        chips_btn_frame = tk.Frame(self.chips_frame, bg="#1e222b")
        chips_btn_frame.pack(fill=tk.X)
        
        # Add 4 popular query chips
        popular_questions = [
            ("Track Order", "How can I track my order?"),
            ("Returns", "What is your return policy?"),
            ("Shipping Time", "How long does shipping take?"),
            ("Contact Us", "How do I contact customer support?")
        ]
        
        for name, query in popular_questions:
            btn = tk.Button(
                chips_btn_frame,
                text=name,
                bg="#2c313c",
                fg="#ffffff",
                activebackground="#3e4451",
                activeforeground="#ffffff",
                bd=0,
                cursor="hand2",
                command=lambda q=query: self.click_chip(q),
                padx=10,
                pady=4,
                font=("Segoe UI", 9)
            )
            btn.pack(side=tk.LEFT, padx=(0, 6))
            
        # Message input area
        input_frame = tk.Frame(self.root, bg="#21252b", padx=15, pady=15)
        input_frame.pack(fill=tk.X)
        
        self.entry_box = tk.Entry(
            input_frame, 
            bg="#1e222b", 
            fg="#ffffff", 
            insertbackground="#528bff",
            bd=0, 
            highlightthickness=1, 
            highlightbackground="#3e4451", 
            highlightcolor="#528bff",
            font=("Segoe UI", 11)
        )
        self.entry_box.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, ipady=8, padx=(0, 10))
        self.entry_box.bind("<Return>", lambda e: self.send_message())
        
        self.send_btn = tk.Button(
            input_frame, 
            text="Send", 
            bg="#528bff", 
            fg="#ffffff", 
            activebackground="#4078e2", 
            activeforeground="#ffffff", 
            bd=0, 
            cursor="hand2", 
            command=self.send_message,
            padx=20,
            font=("Segoe UI", 10, "bold")
        )
        self.send_btn.pack(side=tk.RIGHT, fill=tk.Y)
        
    def click_chip(self, query):
        self.entry_box.delete(0, tk.END)
        self.entry_box.insert(0, query)
        self.send_message()
        
    def send_message(self):
        query = self.entry_box.get().strip()
        if not query:
            return
            
        self.entry_box.delete(0, tk.END)
        
        # User bubble
        self.add_bubble(query, "user")
        
        # Process in background/after delay to look like thinking
        self.root.after(400, lambda: self.process_query(query))
        
    def add_bubble(self, text, sender):
        bubble = ChatBubble(self.chat_container.scrollable_frame, text, sender)
        bubble.pack(fill=tk.X, expand=True)
        
        # Scroll to bottom
        self.root.update_idletasks()
        self.chat_container.canvas.yview_moveto(1.0)
        
    def bot_reply(self, text):
        self.add_bubble(text, "bot")
        
    def process_query(self, user_query):
        # Apply TF-IDF matching
        query_vector = vectorizer.transform([user_query])
        similarities = cosine_similarity(query_vector, tfidf_matrix).flatten()
        
        best_idx = similarities.argmax()
        best_score = similarities[best_idx]
        
        # Confidence threshold
        if best_score > 0.28:
            answer = ANSWERS[best_idx]
            self.bot_reply(answer)
        else:
            # Look for keyword match fallbacks
            matched_categories = []
            keywords = {
                "shipping": "Shipping & Delivery",
                "delivery": "Shipping & Delivery",
                "return": "Returns & Refunds",
                "refund": "Returns & Refunds",
                "exchange": "Returns & Refunds",
                "payment": "Payments & Billing",
                "billing": "Payments & Billing",
                "card": "Payments & Billing",
                "password": "Account Support",
                "account": "Account Support",
                "contact": "Contact",
                "support": "Contact"
            }
            
            clean_q = clean_text(user_query)
            for word, cat in keywords.items():
                if word in clean_q:
                    matched_categories.append(cat)
            
            unique_cats = list(set(matched_categories))
            
            if unique_cats:
                cat_list = ", ".join(unique_cats)
                reply = f"I'm not completely sure about your question (confidence score: {best_score:.2f}), but it seems related to: **{cat_list}**.\n\nHere are some questions you can ask me:\n"
                # Suggest relevant questions
                suggestions = []
                for item in FAQ_DATA:
                    if item["category"] in unique_cats:
                        suggestions.append(f"- {item['question']}")
                reply += "\n".join(suggestions[:3])
                self.bot_reply(reply)
            else:
                self.bot_reply("I'm sorry, I couldn't understand your question. Try asking about order tracking, returns, shipping times, or billing, or click one of the suggested buttons below!")

if __name__ == "__main__":
    root = tk.Tk()
    app = ChatbotApp(root)
    root.mainloop()
