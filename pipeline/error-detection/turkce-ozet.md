# Bir dil modeli kendi yanlış cevabını fark edebilir mi?

Bu turda modelin gerçekten verdiği cevabı değerlendirdik. Model önce soruyu gördü ve dış kaynağa bakmadan bir cevap yazdı. Ardından cevabı sabitledik. Ölçtüğümüz şey, bu cevabın bağımsız değerlendirmede kabul edilme olasılığıydı. Cevabın token olasılıklarını, modelin kendi cevabı hakkındaki Doğru/Yanlış yargısını, cevabın bittiğine dair sinyalleri ve bir kaynaktan doğrulama yapıldığında bu yargının nasıl değiştiğini karşılaştırdık.

## Cevabın sonu ne anlatıyor?

WebQuestions üzerinde Llama 3.1 8B için tek bir dikey çizgi token'ının olasılığı, doğru referans eşleşmelerini diğer cevaplardan ayırırken **0,496 AUROC** verdi. Aynı yerde modelin gerçekten ekrana yazması istenen dikey çizgi ve satır sonunu üretebilen bütün token yollarını sayınca sonuç **0,704** oldu. Tek fark, olasılığını ölçtüğümüz olaydı. İki değerin farkı için %95 güven aralığı **+0,137 ile +0,280**. AUROC burada rastgele seçilmiş bir doğru eşleşmeye, eşleşmeyen bir cevaptan daha yüksek güven verme olasılığını gösteriyor.

Peki bu daha iyi ölçüm sayesinde daha çok hatayı yakaladık mı? Llama'da token olasılığını ve modelin kendi cevabını doğrulama puanını zaten kullanan dedektöre cevap sonunu eklemek AUROC'u yalnızca **0,7144'ten 0,7149'a** çıkardı. On seyrek iç özelliği eklemek de belirgin yarar sağlamadı. SmolLM'de WebQuestions kazancı daha netti. Aynı dedektörü hiç değiştirmeden 768 yeni PopQA sorusuna taşıdığımızda olasılık tahminindeki küçük iyileşme sürdü, ama sıralamadaki kazancın güven aralığı sıfırı içerdi. Genel bir hata dedektörü için belirlediğimiz doğrulama ölçütü karşılanmadı. [WebQuestions sonuçları](fresh-results.md) · [PopQA doğrulama ölçütü](popqa-confirmation.md)

**Yayın açısından en güçlü sonuç**, Llama'daki ölçüm etkisinin bağımsız PopQA deneyinde de çıkması. Tek dikey çizginin verdiği AUROC **0,453**, gerçekten yazdırılacak dizinin verdiği **0,576** oldu. Fark **+0,123**, %95 güven aralığı **+0,033 ile +0,211**. Buna rağmen iki kalibre edilmiş yöntem de en çok güvendiği 384 cevap içinde tam **214** referans hatası kabul etti. Bunu, olgusal güven ölçümlerinde token seçiminin sonucu nasıl değiştirebildiği üzerine bir yöntem makalesi olarak geliştirirdim. [Bağımsız doğrulamanın tüm sonuçları](popqa-results.md)

## En işe yarayan sinyal neydi?

Modelin cevabını değiştirmeden, soruyla arayıp bulduğumuz bir paragrafla cevabı karşılaştırmak. Aşağıdaki sayılar 512 sorudan dedektörün en çok güvendiği 256 cevap içindeki **referansla eşleşmeyen cevap sayısıdır**.

| Veri kümesi | Model | Kaynaksız kontrol | Bulunan paragrafla kontrol |
|---|---|---:|---:|
| SciQ | Qwen | 68 | 36 |
| SciQ | Llama | 60 | 32 |
| SQuAD | Qwen | 220 | 216 |
| SQuAD | Llama | 188 | 179 |

SQuAD'da kalan hata sayısının neden çok yüksek olduğu önemli. Qwen, paragraf verilmeden 512 sorunun yalnızca 41'inde referansla eşleşti. Hangi 256 cevabı seçersek seçelim, içlerinde en az **215** eşleşmeyen cevap bulunmak zorunda. Bulunan paragrafla kontrol bu sınırın yalnızca bir hata üzerinde kaldı. Kullanıcıya güvenli bir cevap verme hedefi için hem sıralama kalitesini hem de hangi oranda cevap verdiğimizi bilmek gerekiyor. [Bulunan paragraflarla deney](retrieval/report.md)

**Doğrulama bütçesi sınırlıysa** kaynaksız doğruluk tahmini %50'ye en yakın cevapları seçmek işe yaradı. Yalnızca cevapların dörtte birini kontrol ederek, hepsini kontrol etmenin Brier kaybında sağladığı düşüşün SciQ'da **%37,7–42,5**'ini, SQuAD'da **%52,3–89,1**'ini elde ettik. Brier kaybı, tahmin edilen doğru cevap olasılığıyla gözlenen sonuç arasındaki karesel hatadır. Dört karşılaştırmada da aynı sayıda rastgele kontrol yapmaktan daha iyi sonuç aldık. Burada tasarruf edilen şey kontrol sayısıdır. Deney, aranan doğru paragrafı içeren 512 paragraflık bir koleksiyonda yapıldı. [Bütçe sonuçları](retrieval/answer-confidence/budget.csv)

## Aynı cevabı tekrar etmek güvenilirlik anlamına geliyor mu?

Qwen'in dört örneklemede de ana cevabıyla aynı anlamı verdiği 71 sorunun 42'si referansla tam eşleşmedi. SmolLM'de bu sayı 73 soruda 36'ydı. Bunların arasında yanlış kişiyi söyleyen model de vardı, “United States” yerine “USA” dediği için yanlış sayılan da. Ayrı bir kör incelemede WebQuestions'ın yanlış saydığı 30 cevabın dördü referansla açıkça eşdeğer, 18'i kısmi veya belirsizdi. Bulguların bugünkü kapsamı, gerçek dünyadaki bütün yanlışları saptamaktan daha dar. [Anlamsal uyum deneyi](semantic-evaluation.md) · [Kör değerlendirme](reference-audit/README.md)

**Bundan sonraki araştırma sorusu** şu: Model yanlış bir olguya mı inanıyor, yoksa sorunun başka bir geçerli yorumunu mu cevaplıyor? Bunu sınamak için aynı sorunun belirsiz ve netleştirilmiş iki sürümünü hazırlayıp, birden fazla değerlendiriciye olası cevapları model puanlarını göstermeden işaretletmek gerekir. İç özelliklerin, sıradan olasılık ve kaynak doğrulama sinyallerinin kaçırdığı *gerçek ve tutarlı* hataları yakalayıp yakalamadığı o zaman ölçülebilir. [Ayrıntılı rapor ve gelecek deneyler](final-report.md)

Sonraki deneyde yanıtı sabit tutup doğrulayıcının erişebildiği kaynağı değiştirdik. Bulguları BoolQ’da ayrıca sınadık ve yanıt sonu işaretini yeni SciQ sorularında ölçtük. [Yeni deneylerin Türkçe özeti](../missing-evidence/turkce-ozet.md)
