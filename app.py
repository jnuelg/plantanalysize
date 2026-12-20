import os
from typing import List
from pydantic import BaseModel, Field
from PIL import Image
from  import files
from google import genai
from google.genai import types

try:
    from  import userdata
    api_key = userdata.get("GEMINI_API_KEY")
except Exception:
    api_key = None

if not api_key:
    api_key = os.environ.get("GEMINI_API_KEY") or input("Yeni Gemini API Anahtarını girin: ").strip()

client = genai.Client(api_key=api_key)
MODEL_ID = "gemini-3.5-flash-lite"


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


def gorselleri_yukle() -> List[tuple]:
    print("Lütfen bitkinin GENEL FORM ve YAKIN SÜRGÜN/YAPRAK fotoğraflarını yükleyin...")
    uploaded = files.upload()
    images = []
    for filename in uploaded.keys():
        try:
            img = Image.open(filename).convert("RGB")
            img.thumbnail((1600, 1600))
            images.append((filename, img))
        except Exception as e:
            print(f"'{filename}' açılamadı: {e}")
    return images


def degerlendirmeyi_yazdir(sonuc: KatmanliDegerlendirme) -> None:
    print("\n" + "=" * 75)
    print(f"📌 {sonuc.katman_basligi} (Katman {sonuc.katman_no})")
    print("=" * 75)
    print(f"\nÖzet Gözlem:\n{sonuc.genel_gozlem_ozeti}\n")

    print("📊 Olasılık Sıralaması (Kesin Teşhis Değildir):")
    sirali = sorted(sonuc.olasilik_siralamasi, key=lambda x: x.olasilik_yuzdesi, reverse=True)
    for idx, item in enumerate(sirali, start=1):
        print(f"\n  {idx}. {item.element_ve_durum} — Tahmini Olasılık: %{item.olasilik_yuzdesi}")
        print(f"     • Görsel Dayanak: {item.gorsel_dayanak}")
        print(f"     • Doğrulanacak Fiziksel İpuçları:")
        for ipucu in item.dogrulanacak_fiziksel_ipuclari:
            print(f"       - {ipucu}")

    if not sonuc.yeterli_dogrulama_saglandi_mi and sonuc.katman_sorulari:
        print("\n🔎 Katmanlı Doğrulama Soruları:")
        for q_idx, soru in enumerate(sonuc.katman_sorulari, start=1):
            print(f"   {q_idx}) {soru}")


def katmanli_analiz_baslat(maks_katman: int = 4) -> None:
    gorsel_listesi = gorselleri_yukle()
    if not gorsel_listesi:
        print("Hiç geçerli görsel yüklenmedi. İşlem sonlandırıldı.")
        return

    print(f"\n{len(gorsel_listesi)} görsel yüklendi: {[name for name, _ in gorsel_listesi]}")
    bitki_turu = input("Bitki/ağaç türü (biliniyorsa yazın, yoksa Enter'a basın): ").strip() or "Belirtilmedi"

    chat = client.chats.create(
        model=MODEL_ID,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            response_mime_type="application/json",
            response_schema=KatmanliDegerlendirme,
        ),
    )

    ilk_mesaj_icerigi = [
        f"Bitki/Ağaç Türü: {bitki_turu}\n"
        "Aşağıda bitkinin genel form ve/veya yakın sürgün/yaprak fotoğrafları yer alıyor. "
        "Katman 1 analizini yap; olasılık sıralaması, fiziksel doğrulama ipuçları ve ilk katman sorularını üret."
    ]
    for dosya_adi, pil_img in gorsel_listesi:
        ilk_mesaj_icerigi.append(f"Görsel Dosyası: {dosya_adi}")
        ilk_mesaj_icerigi.append(pil_img)

    response = chat.send_message(ilk_mesaj_icerigi)
    sonuc = KatmanliDegerlendirme.model_validate_json(response.text)
    degerlendirmeyi_yazdir(sonuc)

    for katman in range(2, maks_katman + 1):
        if sonuc.yeterli_dogrulama_saglandi_mi:
            print("\n✅ Yeterli doğrulama bilgisi toplandı.")
            break

        print("\n" + "-" * 75)
        kullanici_yaniti = input(
            "Yukarıdaki sorulara yanıtlarınızı yazın (çıkmak için 'q' yazın): "
        ).strip()

        if kullanici_yaniti.lower() in {"q", "quit", "cik", "çık"}:
            print("Analiz sonlandırıldı.")
            break

        if not kullanici_yaniti:
            kullanici_yaniti = "Bu katman için net bilgi verilmedi; mevcut bilgilerle devam et."

        guncelleme_promptu = (
            f"Kullanıcının Katman {sonuc.katman_no} sorularına verdiği yanıtlar:\n"
            f"\"{kullanici_yaniti}\"\n\n"
            f"Bu yanıtları dikkate alarak Katman {katman} değerlendirmesini yap: "
            "olasılık yüzdelerini ve sıralamasını güncelle, doğrulanacak fiziksel ipuçlarını netleştir "
            "ve gerekirse bir sonraki katmanın sorularını sor."
        )
        response = chat.send_message(guncelleme_promptu)
        sonuc = KatmanliDegerlendirme.model_validate_json(response.text)
        degerlendirmeyi_yazdir(sonuc)


katmanli_analiz_baslat(maks_katman=4)

import os
from typing import List, Optional
from pydantic import BaseModel
from PIL import Image
import gradio as gr
from google import genai
from google.genai import types

MODEL_ID = "gemini-3.5-flash-lite"


class BesinOlasiligi(BaseModel):
    element_ve_durum: str
    olasilik_yuzdesi: int
    gorsel_dayanak: str
    dogrulanacak_fiziksel_ipuclari: List[str]


class KatmanliDegerlendirme(BaseModel):
    katman_no: int
    katman_basligi: str
    genel_gozlem_ozeti: str
    olasilik_siralamasi: List[BesinOlasiligi]
    katman_sorulari: List[str]
    yeterli_dogrulama_saglandi_mi: bool


SYSTEM_INSTRUCTION = """
Sen Peyzaj Mimarlığı alanında uzmanlaşmış bir yapay zeka bitki sağlığı analiz asistanısın.
ASLA kesin teşhis koyma; olasılık sıralaması, belirsizlik ve sahada doğrulanacak fiziksel ipuçları ver.
Genel ağaç/bitki formu ile yakın sürgün/yaprak fotoğraflarını birlikte değerlendir.
Katmanlı ilerle (yaşlı/genç doku, toprak nemi/drenaj, gübreleme geçmişi, çevresel etkenler).
Yanıtları Türkçe yaz.
"""


def get_client(api_key_input: str) -> genai.Client:
    key = (api_key_input or os.environ.get("GEMINI_API_KEY") or "").strip()
    if not key:
        raise gr.Error("Lütfen Gemini API Key girin.")
    return genai.Client(api_key=key)


def format_sonuc(sonuc: KatmanliDegerlendirme) -> str:
    sirali = sorted(sonuc.olasilik_siralamasi, key=lambda x: x.olasilik_yuzdesi, reverse=True)
    lines = [
        f"### {sonuc.katman_basligi} (Katman {sonuc.katman_no})",
        sonuc.genel_gozlem_ozeti,
        "#### Olasılık Sıralaması (Kesin Teşhis Değildir)",
    ]
    for i, item in enumerate(sirali, start=1):
        lines.append(f"**{i}. {item.element_ve_durum} — %{item.olasilik_yuzdesi}**")
        lines.append(f"- Görsel dayanak: {item.gorsel_dayanak}")
        lines.append("- Doğrulanacak fiziksel ipuçları: " + "; ".join(item.dogrulanacak_fiziksel_ipuclari))
    if sonuc.katman_sorulari and not sonuc.yeterli_dogrulama_saglandi_mi:
        lines.append("#### Katmanlı Doğrulama Soruları")
        for idx, q in enumerate(sonuc.katman_sorulari, start=1):
            lines.append(f"{idx}. {q}")
    else:
        lines.append("✅ Yeterli doğrulama bilgisi toplandı.")
    return "\n".join(lines)


def analiz_baslat(api_key_input, bitki_turu, genel_form, yakin_surgun):
    if genel_form is None and yakin_surgun is None:
        raise gr.Error("En az bir fotoğraf yükleyin.")
    client = get_client(api_key_input)
    chat = client.chats.create(
        model=MODEL_ID,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            response_mime_type="application/json",
            response_schema=KatmanliDegerlendirme,
        ),
    )
    icerik = [f"Bitki/Ağaç Türü: {(bitki_turu or '').strip() or 'Belirtilmedi'}\nKatman 1 analizini yap."]
    for etiket, img in [("Genel form", genel_form), ("Yakın sürgün/yaprak", yakin_surgun)]:
        if img is not None:
            kopya = img.convert("RGB")
            kopya.thumbnail((1600, 1600))
            icerik.extend([f"Görsel: {etiket}", kopya])
    resp = chat.send_message(icerik)
    sonuc = KatmanliDegerlendirme.model_validate_json(resp.text)
    rapor = format_sonuc(sonuc)
    return rapor, [{"role": "assistant", "content": rapor}], {"chat": chat, "katman": sonuc.katman_no}


def katman_yanitla(kullanici_yaniti, chatbot_msgs, state):
    if not state or "chat" not in state:
        raise gr.Error("Önce 'Analizi Başlat' butonuna basın.")
    yanit = (kullanici_yaniti or "").strip()
    if not yanit:
        raise gr.Error("Bir yanıt yazın.")
    chat = state["chat"]
    sonraki = state["katman"] + 1
    resp = chat.send_message(
        f"Kullanıcının Katman {state['katman']} yanıtı: \"{yanit}\"\n"
        f"Katman {sonraki} değerlendirmesini yap: olasılıkları güncelle, fiziksel ipuçlarını netleştir ve gerekirse yeni sorular sor."
    )
    sonuc = KatmanliDegerlendirme.model_validate_json(resp.text)
    rapor = format_sonuc(sonuc)
    msgs = list(chatbot_msgs) + [{"role": "user", "content": yanit}, {"role": "assistant", "content": rapor}]
    return rapor, msgs, {"chat": chat, "katman": sonuc.katman_no}, ""


with gr.Blocks(title="Katmanlı Bitki Besin Analizi") as demo:
    gr.Markdown("## Peyzaj Bitki Sağlığı — Katmanlı Olasılık Analizi")
    with gr.Row():
        api_key_box = gr.Textbox(label="Gemini API Key", type="password")
        turu_box = gr.Textbox(label="Bitki / Ağaç Türü", placeholder="Örn: Zea mays")
    with gr.Row():
        form_img = gr.Image(type="pil", label="Genel Form Fotoğrafı")
        surgun_img = gr.Image(type="pil", label="Yakın Sürgün / Yaprak Fotoğrafı")
    baslat_btn = gr.Button("Analizi Başlat", variant="primary")
    rapor_out = gr.Markdown()
    chat_out = gr.Chatbot(label="Katmanlı Doğrulama Geçmişi")
    yanit_box = gr.Textbox(label="Katman Sorularına Yanıtınız")
    gonder_btn = gr.Button("Yanıtı Gönder ve Güncelle")
    session_state = gr.State({})

    baslat_btn.click(analiz_baslat, [api_key_box, turu_box, form_img, surgun_img], [rapor_out, chat_out, session_state])
    gonder_btn.click(katman_yanitla, [yanit_box, chat_out, session_state], [rapor_out, chat_out, session_state, yanit_box])

demo.close()
demo.launch()
