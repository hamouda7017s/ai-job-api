import os
from openai import OpenAI

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def optimize_resume(resume_text: str, job_title: str, language: str = "ar") -> str:
    # System prompt: قواعد ثابتة للسلامة والجودة
    system_prompt = (
        "أنت خبير توظيف. حسّن السيرة الذاتية لتناسب الوظيفة المستهدفة. "
        "لا تخترع خبرات أو شهادات غير موجودة. "
        "اكتب بأسلوب احترافي وواضح. "
        "ركّز على الخبرات والمهارات ذات الصلة، وقلّل غير المرتبط دون حذف نهائي."
    )

    # User prompt: بيانات المستخدم
    schema_hint = """
أنت ملزم بإخراج JSON فقط دون أي نص إضافي.
المفاتيح المطلوبة EXACTLY:
{
  "summary_points": [string, string, string],
  "optimized_resume": string,
  "suggestions": [string, string, string, string, string]
}
قواعد:
- لا تضف أي مفاتيح أخرى
- لا تستخدم Markdown
- لا تضع أي تعليق خارج JSON
- لا تخترع خبرات أو شهادات غير موجودة في السيرة
"""

    user_prompt = f"""
{schema_hint}

[Resume]
{resume_text}

[Target Job Title]
{job_title}

[Language]
{language}

أخرج JSON مطابق تمامًا للمخطط.
"""

    resp = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.3
    )

    return resp.choices[0].message.content
