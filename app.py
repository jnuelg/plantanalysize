import os
from typing import List
import streamlit as st
from pydantic import BaseModel, Field
from PIL import Image
from google import genai
from google.genai import types

MODEL_ID = "gemini-3.5-flash-lite"
MAX_KATMAN = 4


class BesinOlasiligi(BaseModel):
    element_ve_durum: str = Field(
        description="Örn: 'Azot (N) Eksikliği', 'Demir (Fe) Eksikliği', 'Potasyum (K) Eksikliği' veya 'Aşırı Gübreleme / Tuzluluk'"
    )
    olasilik_yuzdesi: int = Field(
        description="0-100 arasında tahmini olasılık puanı; olası hipotezlerin toplamı yaklaşık 100 olacak şekilde sıralanmalı"
    )
    gorsel_dayanak: str = Field(
        description="Genel form veya yakın sürgün fotoğrafında gözlenen somut görsel bulgular"
    )
    dogrulanacak_fiziksel_ipuclari: List[str] = Field(
        description="Arazide veya numunede kontrol edilecek fiziksel ipuçları"
    )


class KatmanliDegerlendirme(BaseModel):
    katman_no: int = Field(description="Mevcut doğrulama katmanı numarası (1, 2, 3...)")
    katman_basligi: str = Field(description="Katman başlığı")
    genel_gozlem_ozeti: str = Field(
        description="Kesin teşhis içermeyen, belirsizlikleri de belirten kısa peyzaj/bitki sağlığı özeti"
    )
    olasilik_siralamasi: List[BesinOlasiligi] = Field(
        description="En yüksek olasılıktan en düşüğe sıralı besin elementi eksiklik/fazlalık hipotezleri"
    )
    katman_sorulari: List[str] = Field(
        description="Bu katmanda olasılıkları netleştirmek için kullanıcıya sorulacak 2-3 kısa soru"
    )
    yeterli_dogrulama_saglandi_mi: bool = Field(
        description="Kullanıcı yanıtlarıyla hipotezler yeterince ayrıştıysa True, yeni katman gerekiyorsa False"
    )


SYSTEM_INSTRUCTION = """
Sen Peyzaj Mimarlığı alanında uzmanlaşmış bir yapay zeka bitki sağlığı analiz asistanısın.
Görevin, kullanıcının yüklediği bitki fotoğraflarından (genel form ve yakın sürgün/yaprak)
besin elementi eksiklik ve fazlalıklarını değerlendirmektir.

KURALLAR:
1. ASLA kesin teşhis koyma. Her zaman olasılık sıralaması, belirsizlik ve alternatif hipotezler sun.
2. Hem genel formu hem de yakın sürgün/yaprak detaylarını birlikte yorumla.
3. Mobil elementlerde (N, P, K, Mg) belirtiler önce yaşlı yapraklarda; immobil/daha az mobil elementlerde (Fe, Ca, B, Zn, Mn) genç dokularda belirginleşir; aşırı tuz/gübrede kök ve kenar yanıkları öne çıkar.
4. Her adımda sahada doğrulanacak somut fiziksel ipuçları ver.
5. Katmanlı ilerle: önce sürgün/yaprak yaşı, sonra toprak nemi/drenaj, ardından gübreleme/uygulama geçmişi ve çevresel etkenler.
6. Yanıtlarını Türkçe ve net yaz.
"""


def get_api_key(manuel_key: str) -> str:
    if manuel_key and manuel_key.strip():
        return manuel_key.strip()
    try:
        secret_key = st.secrets.get("GEMINI_API_KEY", "")
        if secret_key:
            return str(secret_key).strip()
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY", "").strip()


def gorseli_hazirla(uploaded_file) -> Image.Image:
    img = Image.open(uploaded_file).convert("RGB")
    img.thumbnail((1600, 1600))
    return img


def degerlendirmeyi_goster(sonuc: KatmanliDegerlendirme) -> None:
    st.subheader(f"📌 {sonuc.katman_basligi} (Katman {sonuc.katman_no})")
    st.write(sonuc.genel_gozlem_ozeti)

    st.markdown("#### 📊 Olasılık Sıralaması (Kesin Teşhis Değildir)")
    sirali = sorted(sonuc.olasilik_siralamasi, key=lambda x: x.olasilik_yuzdesi, reverse=True)
    for idx, item in enumerate(sirali, start=1):
        with st.container(border=True):
            st.markdown(f"**{idx}. {item.element_ve_durum}** — Tahmini Olasılık: **%{item.olasilik_yuzdesi}**")
            st.progress(min(max(item.olasilik_yuzdesi, 0), 100) / 100)
            st.write(f"**Görsel Dayanak:** {item.gorsel_dayanak}")
            if item.dogrulanacak_fiziksel_ipuclari:
                st.write("**Doğrulanacak Fiziksel İpuçları:**")
                for ipucu in item.dogrulanacak_fiziksel_ipuclari:
                    st.markdown(f"- {ipucu}")

    if not sonuc.yeterli_dogrulama_saglandi_mi and sonuc.katman_sorulari:
        st.markdown("#### 🔎 Katmanlı Doğrulama Soruları")
        for q_idx, soru in enumerate(sonuc.katman_sorulari, start=1):
            st.markdown(f"{q_idx}. {soru}")
    else:
        st.success("✅ Yeterli doğrulama bilgisi toplandı.")


st.set_page_config(page_title="Katmanlı Bitki Besin Analizi", layout="wide")
st.title("🌿 Peyzaj Bitki Sağlığı — Katmanlı Olasılık Analizi")
st.caption("Genel form ve yakın sürgün/yaprak fotoğraflarıyla katmanlı ön değerlendirme (kesin teşhis yerine geçmez).")

if "chat" not in st.session_state:
    st.session_state.chat = None
if "gecmis" not in st.session_state:
    st.session_state.gecmis = []
if "aktif_sonuc" not in st.session_state:
    st.session_state.aktif_sonuc = None

with st.sidebar:
    st.header("Ayarlar")
    manuel_api_key = st.text_input(
        "Gemini API Key (opsiyonel)",
        type="password",
        help="Streamlit Secrets veya ortam değişkeninde GEMINI_API_KEY tanımlıysa boş bırakabilirsiniz.",
    )
    bitki_turu = st.text_input("Bitki / Ağaç Türü", placeholder="Örn: Olea europaea veya Zea mays")
    if st.button("Oturumu Sıfırla", use_container_width=True):
        st.session_state.chat = None
        st.session_state.gecmis = []
        st.session_state.aktif_sonuc = None
        st.rerun()

col1, col2 = st.columns(2)
with col1:
    form_dosya = st.file_uploader("Genel Form Fotoğrafı", type=["jpg", "jpeg", "png", "webp"])
with col2:
    surgun_dosya = st.file_uploader("Yakın Sürgün / Yaprak Fotoğrafı", type=["jpg", "jpeg", "png", "webp"])

preview_cols = st.columns(2)
if form_dosya is not None:
    preview_cols[0].image(form_dosya, caption="Genel Form", use_container_width=True)
if surgun_dosya is not None:
    preview_cols[1].image(surgun_dosya, caption="Yakın Sürgün / Yaprak", use_container_width=True)

if st.button("Analizi Başlat", type="primary"):
    api_key = get_api_key(manuel_api_key)
    if not api_key:
        st.error("Lütfen bir Gemini API Key girin veya Secrets / ortam değişkeni tanımlayın.")
        st.stop()
    if form_dosya is None and surgun_dosya is None:
        st.error("En az bir fotoğraf yükleyin.")
        st.stop()

    client = genai.Client(api_key=api_key)
    chat = client.chats.create(
        model=MODEL_ID,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            response_mime_type="application/json",
            response_schema=KatmanliDegerlendirme,
        ),
    )

    tur_metni = (bitki_turu or "").strip() or "Belirtilmedi"
    icerik = [
        f"Bitki/Ağaç Türü: {tur_metni}\n"
        "Aşağıda bitkinin genel form ve/veya yakın sürgün/yaprak fotoğrafları yer alıyor. "
        "Katman 1 analizini yap; olasılık sıralaması, fiziksel doğrulama ipuçları ve ilk katman sorularını üret."
    ]
    for etiket, dosya in [("Genel form", form_dosya), ("Yakın sürgün/yaprak", surgun_dosya)]:
        if dosya is not None:
            icerik.append(f"Görsel Dosyası ({etiket}): {dosya.name}")
            icerik.append(gorseli_hazirla(dosya))

    with st.spinner("Katman 1 analizi yapılıyor..."):
        resp = chat.send_message(icerik)
        sonuc = KatmanliDegerlendirme.model_validate_json(resp.text)

    st.session_state.chat = chat
    st.session_state.aktif_sonuc = sonuc
    st.session_state.gecmis = [{"role": "assistant", "sonuc": sonuc}]

if st.session_state.aktif_sonuc is not None:
    st.divider()
    degerlendirmeyi_goster(st.session_state.aktif_sonuc)

    mevcut_katman = st.session_state.aktif_sonuc.katman_no
    yeterli = st.session_state.aktif_sonuc.yeterli_dogrulama_saglandi_mi

    if not yeterli and mevcut_katman < MAX_KATMAN and st.session_state.chat is not None:
        st.divider()
        with st.form("katman_formu", clear_on_submit=True):
            kullanici_yaniti = st.text_area(
                f"Katman {mevcut_katman} sorularına yanıtlarınız",
                placeholder="Yaprak yaşı, sulama/drenaj durumu, gübre geçmişi...",
            )
            gonder = st.form_submit_button("Yanıtı Gönder ve Sonraki Katmana Geç")

        if gonder:
            yanit_temiz = (kullanici_yaniti or "").strip() or (
                "Bu katman için net bilgi verilmedi; mevcut bilgilerle devam et."
            )
            sonraki_katman = mevcut_katman + 1
            prompt = (
                f"Kullanıcının Katman {mevcut_katman} sorularına verdiği yanıtlar:\n"
                f"\"{yanit_temiz}\"\n\n"
                f"Bu yanıtları dikkate alarak Katman {sonraki_katman} değerlendirmesini yap: "
                "olasılık yüzdelerini ve sıralamasını güncelle, doğrulanacak fiziksel ipuçlarını netleştir "
                "ve gerekirse bir sonraki katmanın sorularını sor."
            )
            with st.spinner(f"Katman {sonraki_katman} güncelleniyor..."):
                resp = st.session_state.chat.send_message(prompt)
                yeni_sonuc = KatmanliDegerlendirme.model_validate_json(resp.text)

            st.session_state.gecmis.append({"role": "user", "text": yanit_temiz})
            st.session_state.gecmis.append({"role": "assistant", "sonuc": yeni_sonuc})
            st.session_state.aktif_sonuc = yeni_sonuc
            st.rerun()

if len(st.session_state.gecmis) > 1:
    with st.expander("Katman Geçmişi"):
        for kayit in st.session_state.gecmis:
            if kayit["role"] == "user":
                st.markdown(f"**Kullanıcı yanıtı:** {kayit['text']}")
            else:
                s = kayit["sonuc"]
                st.markdown(f"**Katman {s.katman_no} — {s.katman_basligi}:** {s.genel_gozlem_ozeti}")
