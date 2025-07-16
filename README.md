# Hybrid Music Instruments Recommender
# سیستم پیشنهادگر هیبریدی ابزارهای موسیقی




[English](#english) | [فارسی](#farsi)
---







<!-- English section -->
<a name="english"></a>
An end-to-end hybrid recommendation system that combines collaborative filtering (ALS) with sentiment analysis (DistilBERT) to suggest musical instruments based on user reviews. Deployed as an interactive web app using Gradio and hosted on Hugging Face Spaces.

---

## 📂 Project Structure

```
├── app.py                # Main application with data prep, model pipelines, and Gradio interface
├── Musical_instruments_reviews.csv  # Raw Amazon reviews dataset (100 rows for demo)
├── requirements.txt      # Python dependencies
└── README.md             # Project overview and instructions
```

## 🚀 Demo

Try the live demo on Hugging Face Spaces:

[**🔗 Live Demo (Hugging Face)**](https://huggingface.co/spaces/mirlohi/Bert_colaborative_analytics)



---

## 🌟 Features

- **Preprocessing**: Cleans review text, encodes users & items with `LabelEncoder`.
- **Sentiment Analysis**: Fine-tunes DistilBERT for 3-class classification (negative, neutral, positive).
- **Collaborative Filtering**: Trains an ALS model (`implicit.als`) with 50 latent factors.
- **Hybrid Scoring**: Combines ALS prediction (70%) and average sentiment score (30%).
- **Interactive UI**: Gradio app lets you select a user ID and get top-5 recommended ASINs.

---

## 📖 References

- **Dataset**: [Amazon Musical Instruments Reviews](https://www.kaggle.com/code/sahilmb26/sentiment-analysis-amazon-review-dataset)
- **Reference Article**: *BERT-enhanced sentiment analysis for personalized e-commerce recommendations*, Springer. [Link](https://link.springer.com/article/10.1007/s11042-023-17689-5)

## ⚙️ Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/YourUser/your-repo.git
   cd your-repo
   ```
2. **Create a virtual environment**
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

---

## 📝 Usage

- **Local**:

  ```bash
  python app.py
  ```

  Then open `http://localhost:7860` to interact.

- **Hugging Face Spaces**: Push to your Space repository; Gradio will auto-detect `app.py`.

---

## 👤 Author

**Amin Mirlohi**\
[GitHub](https://github.com/aminmirr) | [LinkedIn](https://www.linkedin.com/in/amin-mirlohi/)







<!-- Persian section -->
<a name="farsi"></a>

# سیستم پیشنهادگر هیبریدی ابزارهای موسیقی

یک سیستم پیشنهادگر انتها به انتها که فیلتر اشتراکی (ALS) را با تحلیل احساسات (DistilBERT) ترکیب می‌کند تا براساس نقدهای کاربران، ابزارهای موسیقی را پیشنهاد دهد. رابط وب تعاملی با Gradio ساخته و در Hugging Face Spaces میزبانی شده است.

---

## 📂 ساختار پروژه

```
├── app.py                # برنامه اصلی شامل آماده‌سازی داده، مدل‌ها و رابط Gradio
├── Musical_instruments_reviews.csv  # دیتاست نقدهای آمازون (100 ردیف برای دمو)
├── requirements.txt      # پیش‌نیازهای پایتون
└── README.md             # توضیحات و راهنما
```

---

## 🚀 دموی زنده

دموی تعاملی را در Hugging Face Spaces مشاهده کنید:

[**🔗 دمو (Hugging Face)**](https://huggingface.co/spaces/mirlohi/Bert_colaborative_analytics)


---

## 🌟 ویژگی‌ها

- **پیش‌پردازش**: پاک‌سازی متن نقدها و کدگذاری کاربران و آیتم‌ها با `LabelEncoder`.
- **تحلیل احساسات**: فاین‌تیون DistilBERT برای طبقه‌بندی سه‌حالته (منفی، خنثی، مثبت).
- **فیلتر همکاری**: آموزش مدل ALS (`implicit.als`) با 50 عامل پنهان.
- **رتبه‌بندی هیبرید**: ترکیب تحلیل احساسات کامنت‌ها ALS (70٪) و میانگین نمره (30٪).
- **رابط کاربری تعاملی**: برنامه Gradio برای انتخاب شناسه کاربر و دریافت 5 پیشنهاد برتر.

---

## 📖 منابع

- **دیتاست**: [Amazon Musical Instruments Reviews](https://www.kaggle.com/code/sahilmb26/sentiment-analysis-amazon-review-dataset)
- **مقاله مرجع**: *BERT-enhanced sentiment analysis for personalized e-commerce recommendations*، Springer. [لینک مقاله](https://link.springer.com/article/10.1007/s11042-023-17689-5)

---

## ⚙️ نصب

1. **کلون کردن مخزن**
   ```bash
   git clone https://github.com/YourUser/your-repo.git
   cd your-repo
   ```
2. **ایجاد محیط مجازی**
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # در ویندوز: venv\Scripts\activate
   ```
3. **نصب پیش‌نیازها**
   ```bash
   pip install -r requirements.txt
   ```

---

## 📝 استفاده

- **محلی**:

  ```bash
  python app.py
  ```

  سپس به `http://localhost:7860` مراجعه کنید.

- **Hugging Face Spaces**: مخزن را در Space خود پوش کنید؛ Gradio به‌صورت خودکار `app.py` را شناسایی می‌کند.

---

## 👤 نویسنده

**امین میرلوحی**\
[GitHub](https://github.com/aminmirr) | [LinkedIn](https://www.linkedin.com/in/amin-mirlohi/)


