# mocap — مارکرلس موشن کپچر کاتانا

ریگینگ **فریم‌به‌فریم** بدن + شمشیر از ویدیوی بدون مارکر، و استخراج حرکات
دفاع/گارد از ویدیوی بلند آموزشی.

> وضعیت فعلی مخزن: پایپ‌لاین کامل و تست‌شده است، ولی **ویدیوها هنوز آپلود
> نشده‌اند**. کافی است فایل‌ها را در `videos/` بگذارید (یا در چت آپلود کنید)
> و مرحله ۴ را اجرا کنید.

---

## ۱. چه چیزی تولید می‌شود (برای هر ویدیو)

| فایل | توضیح |
|---|---|
| `motion.json` | همه‌چیز: ۲D لندمارک بدن، ۳D مفاصل (متر)، ۴×۴ ماتریس دوران/موقعیت هر مفصل، دنباله‌ی شمشیر، گارد هر فریم، اطمینان هر فریم |
| `motion.npz` | همان داده به‌صورت آرایه‌ی numpy برای اسکریپت‌نویسی سریع |
| `motion.bvh` | اسکلت + زنجیره‌ی شمشیر (kashira→tsuba→blade_mid→kissaki) برای Blender/Maya/MotionBuilder |
| `rig_hierarchy.fbx` | سلسله‌مراتب ریگ با پوز rest برای import در Unity/Unreal |
| `import_in_blender.py` | اسکریپت آماده: `blender -P import_in_blender.py -- <take_dir>` |
| `masks/sword/mask_XXXXXX.png` | ماسک دقیق شمشیر در هر فریم (برای rotoscoping/کامپوزیت) |
| `preview/preview_overlay.mp4` | ویدیوی کنترل با اسکلت و شمشیر روی تصویر |
| `preview/qa_contact_sheet.jpg` | برگه‌ی تماس برای بازبینی سریع |
| `quality.json` | گزارش کیفیت: پوشش لندمارک، اطمینان شمشیر، فریم‌های گم‌شده، لرزش طول استخوان‌ها |
| `guards.csv` | گارد هر فریم + زاویه/سرعت شمشیر (قابل باز کردن در Excel) |
| `defence_events.json` | لحظه‌های دفاع (شروع/پایان/نوع/اطمینان) |
| `guard_windows.json` | پنجره‌های کامل «نمایش گارد» در ویدیوی بلند |
| `defence_clips/*.mp4` | هر پنجره‌ی دفاع به‌صورت کلیپ جدا |

## ۲. نصب

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

مدل‌های MediaPipe یک‌بار در نصب دانلود می‌شوند (`tools/fetch_models.py` اگر
اینترنت سازمانی مدل‌های گوگل را بلاک کند، آن‌ها را از بسته‌ی npm استخراج می‌کند).

## ۳. تست سلامت بدون ویدیوی شما

```bash
PYTHONPATH=src .venv/bin/python -m mocap_katana.selftest
```

روی کلیپ مصنوعی با ground-truth، خطای نوک شمشیر ~۱۴ پیکسل و خطای زاویه ~۳.۵
درجه است (در عرض پردازش ۹۶۰ پیکسل).

## ۴. اجرا

```bash
# ویدیوهای حمله/کاتا (کوتاه، همه‌ی فریم‌ها ریگ می‌شوند)
PYTHONPATH=src .venv/bin/python -m mocap_katana.cli videos/attack_01.mp4 videos/attack_02.mp4 \
    --out out --mode full

# ویدیوی بلند دفاع/گارد (استخراج پنجره‌های دفاع از میان صحبت‌ها)
PYTHONPATH=src .venv/bin/python -m mocap_katana.cli videos/defence_long.mp4 \
    --out out --mode defence
```

گزینه‌های مهم:

* `--max-width 1280` عرض پردازش (بالاتر = دقیق‌تر و کندتر). برای ویدیوی
  طولانی `--max-width 960` توصیه می‌شود.
* `--model 2` مدل Pose (۲ = heavy، دقیق‌ترین).
* `--sword-length 1.02` طول کل کاتانا (kashira→kissaki) به متر. اگر شمشیر
  شما ۱۰۰ یا ۱۰۵ سانتی است این را تنظیم کنید؛ طول در طول کلیپ به‌صورت
  خودکار کالیبره هم می‌شود.
* `--start/--end` برای ریگ کردن فقط یک بازه‌ی فریمی.
* `--masks-only-events` ماسک شمشیر را فقط در فریم‌های دفاع ذخیره کن.

پردازش روی CPU حدود **۰٫۳–۰٫۵ ثانیه بر فریم** است (۱۰۸۰p، مدل heavy)،
یعنی یک ویدیوی ۱ دقیقه‌ای ۳۰fps حدود ۱۰ دقیقه.

## ۵. چطور بدون مارکر کار می‌کند

**بدن:** MediaPipe Pose (heavy) + یک فیلتر One-Euro تطبیقی؛ فریم‌های گم‌شده
با درون‌یابی پر و علامت‌گذاری می‌شوند (هیچ فریمی بی‌صدا رد نمی‌شود).

**شمشیر:** کاتانا در گرفتن دو‌دستی تقریباً یک خط راست از میان **هر دو مشت**
است؛ همین قید فیزیکی محور را می‌دهد و بعد:

1. کاندیدهای زاویه در ±۲۶ درجه حول محور مشت‌ها با امتیاز لبه‌های تصویر،
2. «مارش» از مشت‌ها در دو جهت روی رِیج (ridge) تیغه — مرکز تیغه، نه لبه‌ها —
   با قید پیوستگی تا در جاهایی که تیغه خمیده است (سوری) هم روی شمشیر بماند،
3. تعیین جهت (نوک از بدنه دورتر است و ادامه‌ی محور مشت‌هاست)، طول تیغه با
   کالیبراسیون آنلاین طول کاتانا در کلیپ، و نسبت‌های tsuka/tsuba،
4. برازش انحنای تیغه برای سمت لبه،
5. اگر قفل گم شود، جست‌وجوی سراسری دوباره اجرا و فریم با `relocked: true`
   و اطمینان پایین علامت‌گذاری می‌شود (به‌جای drift بی‌صدا).

**دفاع‌ها:** ویدیوی بلند عمدتاً صحبت/حرکات فرعی است. یک دفاع سه نشانه دارد:
سرعت زاویه‌ای بالای شمشیر در حالی که بدن نسبتاً ساکن است، رسیدن به یک گارد
شناخته‌شده، و ثابت ماندن آن گارد. با همین سه شرط، پنجره‌ها از دل صحبت‌ها
بریده می‌شوند (`guard_windows.json`).

گاردهای تشخیص‌داده‌شده: `chudan, jodan, gedan, hasso, waki, kasumi, side_high,
side_left, side_right` — قواعد در `src/mocap_katana/guards.py` و تست‌هایشان در
`mocap_katana.selftest`.

## ۶. محدودیت‌های واقعی (صادقانه)

* تک‌دوربین: عمق به‌دست‌آمده از Pose مقدار مقیاس‌دار است؛ اگر کاتانا رو به
  دوربین باشد، زاویه در تصویر کوتاه می‌شود و ۳D شمشیر از محور مشت‌ها می‌آید.
  برای دقت بیشتر در ۳D، ویدیو را با زاویه‌ی ۳۰–۴۵ درجه نسبت به صفحه‌ی حرکت
  بگیرید.
* تیغه‌ی خیلی باریک روی پس‌زمینه‌ی پرکنتراست یا تیغه‌ی کاملاً سیاه (shinai)
  ممکن است لبه‌ی کافی ندهد؛ در این حالت اطمینان پایین گزارش می‌شود.
* اگر نوک شمشیر از کادر بیرون برود، طول با کالیبراسیون کلیپ تخمین زده می‌شود
  و در `quality.json` دیده می‌شود.
* ویدیوهای شما باید بدون توقف/برش ناگهانی باشند؛ برش صحنه = قفل گم‌شده
  (که گزارش می‌شود).

## ۷. ساختار مخزن

```
src/mocap_katana/   video.py pose.py sword.py rig.py guards.py pipeline.py cli.py selftest.py
tools/              make_synthetic_clip.py make_long_test.py eval_synthetic.py test_guards.py
testdata/           کلیپ‌های مصنوعی + ground truth
videos/             ← ویدیوهای شما (در گیت نگه داشته نمی‌شوند)
out/                خروجی‌ها (در گیت نگه داشته نمی‌شوند)
```

---

# مرحله ۲ — کاراکتر، کاتانا و کتابخانه‌ی انیمیشن (زیرساخت، آماده)

این بخش **مستقل از ویدیوهای شما** ساخته شده و همه‌چیز به‌صورت برنامه‌نویسی‌شده
(procedural) تولید می‌شود: بدون Blender، بدون دانلود مدل آماده. هر عدد قابل
تنظیم است و خروجی همان چیزی است که موتور بازی می‌گیرد.

## ۲٫۱ کاراکتر ریگ‌شده (خانواده‌ی Y Bot / Mixamo)

```bash
PYTHONPATH=src .venv/bin/python -m mocap_katana.assets.build --out assets
```

| مشخصه | مقدار |
|---|---|
| قد | ۱٫۸۵ متر |
| تعداد بون | ۵۱ (بدن) + ۲ (شمشیر و غلاف) |
| نام‌گذاری | Mixamo (`mixamorig:Hips` … `mixamorig:RightHandPinky3`) |
| پهنای شانه | ۰٫۴۵۵ متر |
| بازه‌ی دست (نوک انگشت تا نوک انگشت) | ۱٫۹۳۸ متر |
| نسبت قد به سر | ۷٫۷۱ سر |

فایل‌ها: `assets/character_heroic_male.glb`،
`assets/skeleton_heroic_male.fbx`، `assets/dimensions.json`.

## ۲٫۲ کاتانا + غلاف (saya) نرمال‌شده

همه‌ی اعداد در یک جدول مشترک (`src/mocap_katana/dims.py`) هستند، پس **ردیاب
مرحله ۱، فایل سه‌بعدی و لایه‌ی انیمیشن همیشه با هم می‌خوانند**:

| جزء | متر |
|---|---|
| nagasa (تیغه، tsuba→kissaki) | ۰٫۷۰ |
| tsuka (دسته) | ۰٫۲۶ |
| کل (kashira→kissaki) | ۰٫۹۶ |
| سوری (انحنا) | ۰٫۰۱۸ |

نقطه‌ی گرفتن دست راست ۱۰٪ و دست چپ ۲۴٪ از kashira؛ tsuba مبدأ مش شمشیر است،
یعنی محور تیغه دقیقاً `+X` مش است و در موتور بدون حدس‌زدن قابل استفاده است.
غلاف روی هیپ چپ، دهانه (koiguchi) رو به جلو، نوک ۱۲ درجه رو به پایین — همان
چیزی که کشیدن (battō) را ممکن می‌کند.

## ۲٫۳ کتابخانه‌ی انیمیشن — ۲۳ کلیپ، ۶۰ فریم بر ثانیه

```bash
PYTHONPATH=src .venv/bin/python -m mocap_katana.anim.clips --out assets
```

خروجی: یک فایل `assets/heroic_male_animations.glb` (۳٫۸ مگابایت، ۲۳ انیمیشن،
۱۰۶ کانال در هر کلیپ) به‌همراه JSON خام هر کلیپ در `assets/clips/` و یک فایل
`assets/heroic_male_animations.fbx` که هر کلیپ به‌صورت یک **take** جدا
(Autodesk/MotionBuilder/Unity) در آن است.

| خانواده | کلیپ‌ها | فریم |
|---|---|---|
| گارد (loop) | `guard_chudan`, `guard_jodan`, `guard_gedan` | ۱۲۰ / ۹۰ / ۹۰ |
| دفlect (parry) | `deflect_above`, `deflect_left`, `deflect_right` | ۳۰ |
| بلاک (دریافت ضربه) | `block_above`, `block_left`, `block_right` | ۴۰ |
| حمله | `attack_kesa`, `attack_kirioroshi`, `draw_slash` | ۴۶ / ۴۶ / ۴۲ |
| واکنش | `hit_reaction`, `hit_reaction_back`, `dodge_backstep` | ۳۶ / ۳۶ / ۳۰ |
| کشیدن/غلاف کردن | `draw_katana`, `sheathe_katana` | ۵۴ / ۷۲ |
| حرکت | `idle_combat`, `walk_guarded`, `run_leap`, `strafe_left`, `strafe_right`, `crouch_ready` | ۱۲۰…۴۰ |

**زمان‌بندی دفlect دقیق است، نه تقریبی** (این مهم‌ترین چیز برای حس Sekiro است):
۰–۴ پیش‌تنش، ۴–۷ اسنپ دو فریمی، **برخورد در فریم ۷**، ۷–۱۱ نگه‌داشتن تماس
(همان پنجره‌ی parry)، ۱۱–۲۰ بازگشت با کمی overshoot، ۲۰–۳۰ ساکن شدن.
بلاک ۴۰ فریمی است و بدنه ۱۴ سانتی‌متر به عقب سُر می‌خورد.

## ۲٫۴ پیش‌نمایش بدون GPU

```bash
PYTHONPATH=src .venv/bin/python -m mocap_katana.gfx.preview --out assets/previews
```

یک رندرر نرم‌افزاری (capsule + z-buffer) که **همان داده‌ی GLB** را می‌کشد؛
برای هر کلیپ یک نوار فریم و در آخر یک montage در
`assets/previews/_montage.jpg` تولید می‌شود.

## ۲٫۵ سلسله‌مراتب شمشیر و غلاف

```
Armature/Hips ── (استخوان‌های بدن)
             ├─ Saya    (غلاف، چسبیده به هیپ؛ در کلیپ‌های بدون شمشیر کشیده)
             └─ … RightHand ── Katana  (شمشیر دقیقاً در دست راست)
```

انیمیشن شمشیر/غلاف در فضای جهانی نوشته و بعد به تبدیل محلی نسبت به والدشان
تبدیل می‌شود، پس در موتور بدون constraint به دست و هیپ چسبیده می‌مانند.

## ۲٫۶ پیش‌نمایش قابل‌پخش (GIF / ویدیو)

هر ۲۳ کلیپ به‌صورت GIF و MP4 رندر شده است. زمان‌بندی هر GIF **دقیقاً** برابر
کلیپ منبع است (کنترل‌شده با `tools/verify_gif.py`، که مستقیم بلوک‌های GIF را
می‌خواند و تأخیر تک‌تک فریم‌ها را چک می‌کند).

```bash
PYTHONPATH=src .venv/bin/python -m mocap_katana.gfx.animate --out assets/media
.venv/bin/python tools/verify_gif.py assets/media/gifs/*.gif
```

| خانواده | پیش‌نمایش |
|---|---|
| همهٔ کلیپ‌ها | `assets/media/all_clips.gif` |
| گارد | `assets/media/guards.gif` |
| دفlect | `assets/media/deflects.gif` |
| بلاک | `assets/media/blocks.gif` |
| حمله | `assets/media/attacks.gif` |
| واکنش | `assets/media/reactions.gif` |
| شمشیر (کشیدن/غلاف) | `assets/media/swordwork.gif` |
| حرکت | `assets/media/locomotion.gif` |

### دفlect — مهم‌ترین کلیپ برای حس Sekiro

![deflect](assets/media/gifs/deflect_above.gif)

### گارد چودان

![chudan](assets/media/gifs/guard_chudan.gif)

### کشیدن کاتانا از غلاف (battō)

![draw](assets/media/gifs/draw_katana.gif)

### راه‌رفتن با گارد (Sekiro-style)

![walk](assets/media/gifs/walk_guarded.gif)

فایل‌های تک‌کلیپی در `assets/media/gifs/` و `assets/media/mp4/` هستند و
فهرست کامل در `assets/media/README.md` آمده است.

## ۲٫۷ ویدیوهای مرجع شما

۱۳ ویدیو در مخزن با Git LFS ذخیره شده‌اند. برای گرفتنشان:

```bash
.venv/bin/python tools/fetch_videos.py --list    # چه چیزی هست
.venv/bin/python tools/fetch_videos.py --out videos
```

اسکریپت مستقیم با پروتکل LFS حرف می‌زند (chunked batch + signed URL) و
sha256 هر فایل را قبل از ذخیره چک می‌کند، پس فایل ناقص هرگز جای ویدیو را
نمی‌گیرد.
