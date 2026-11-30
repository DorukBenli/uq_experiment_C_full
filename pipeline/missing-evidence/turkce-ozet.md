# Kaynak kaybolduğunda aynı yanıta ne kadar güvenebiliriz?

**30 Kasım 2026.** Colab’da NVIDIA L4 üzerinde Qwen2.5-1.5B ve Llama-3.1-8B ile çalıştık. Her model önce soruyu kaynağa bakmadan yanıtladı. Yanıtı sabitledik. Ardından arama havuzunu iki kez kullandık. İlkinde tüm kaynaklar erişilebilirdi. İkincisinde o soruya ait referans paragrafını aramadan çıkardık. Böylece yanıtın doğruluğu sabit kaldı ve doğrulayıcının güvenindeki değişimi ölçebildik.

## Güvenin ortalaması hata tespitindeki kaybı gizleyebiliyor

AUROC burada rastgele seçilen bir doğru yanıta, rastgele seçilen bir yanlış yanıttan daha yüksek güven verme olasılığıdır. Llama’nın SciQ yanıtlarında ortalama güven %61,1’den %61,3’e çıktı. Aynı anda AUROC **0,907’den 0,784’e** düştü. Tek tek yanıtların güveni ortalama **19,2 yüzde puan** değişti. Doğru yanıtlardaki güven kaybı ile yanlış yanıtlardaki artış genel ortalamada birbirini dengeledi. Qwen/SQuAD’da da ortalama %8,0’dan %8,2’ye giderken AUROC 0,950’den 0,802’ye düştü. [Eşleştirilmiş sonuçlar](calibration-results.md)

| Test kümesi (her birinde 512 soru) | Qwen AUROC, kaynak erişilebilir → kaldırılmış | Llama AUROC, kaynak erişilebilir → kaldırılmış |
|---|---:|---:|
| SciQ | 0,941 → 0,810 | 0,907 → 0,784 |
| SQuAD | 0,950 → 0,802 | 0,965 → 0,839 |
| BoolQ | 0,763 → 0,622 | 0,875 → 0,643 |

SciQ ve SQuAD’da aynı anlamı taşıyan bir yanıt, yazımı referanstan farklıysa hata sayılabilir. Bu nedenle bulguyu üçüncü bir veri kümesinde, insanların **evet/hayır** etiketi verdiği BoolQ’da ayrıca sınadık. Llama’da ortalama güven %61,0’dan %60,5’e giderken AUROC 0,875’ten 0,643’e geriledi. Qwen’de ise doğru yanıtlara güven **4,3 puan**, yanlışlara güven **18,5 puan** arttı. Dolayısıyla altı koşulun hepsinde tekrarlanan bulgu doğru ve yanlış yanıtların güven puanlarının birbirine yaklaşmasıdır. İki grubun hareket yönü sorulara ve modele bağlıdır. [BoolQ deneyi](boolq/report.md) · [Grafik](separation.png)

## Kaynak eksikliğini tespit etmek ile yanıt hatasını tespit etmek

Qwen’e yalnızca soru ve paragrafı gösterip “Bu metin soruyu cevaplamak için yeterli mi?” diye sorduk. Puan, SQuAD’da aramanın referans paragrafını getirip getirmediğini **0,955 AUROC** ile sıraladı. Ancak bunun yanına modelin “metin yanıtı destekliyor / çürütüyor / karara yetmiyor” değerlendirmesini eklemek, tek tek yanıtların hata olasılığını güvenilir biçimde iyileştirmedi. Mevcut doğrulayıcı zaten yanıtın olasılığını, metinle örtüşmesini ve iki farklı sırayla sorulan doğru/yanlış kararını kullanıyordu. [Ek sinyal deneyleri](status-results.md)

Etiketsiz bir soru grubunda kaç kaynağın eksik olduğunu da tahmin ettik. Aramadaki birinci ve ikinci paragrafın benzerlik farkını SciQ üzerinde kalibre eden yöntem, tüm kaynaklar erişilebilirken **SQuAD’ı %75,6**, **BoolQ’yu %57,2 eksik** gösterdi. BoolQ’nun kendi eğitim sorularını kalibrasyon için kullanınca, aynı 512 test sorusu ve aynı eksiltme senaryoları üzerindeki ortalama mutlak hata **29,1 puandan 3,3 puana** düştü. SQuAD’daki güçlü anlamsal sıralama da tek başına çözüm olmadı: SciQ’ya göre ayarlanan Qwen yeterlilik puanı eksiksiz SQuAD havuzunda %66,7 kayıp bildirdi. [İzleme ve bağımsız aktarım deneyleri](monitor/README.md)

Doğrulayıcıyı hem kaynak mevcutken hem kaynak kaldırıldığında eğitmek, tam kayıp altında SciQ ve BoolQ’da iki modele de yaradı. SQuAD’da iyileşme istatistiksel olarak ayırt edilemedi. Ayrıca bir kaynağın kaldırılması tüm kanıtların kaybolduğu anlamına gelmiyor. SQuAD’da 512 alternatif paragrafın 270’i aynı makaleden geldi. Alternatif paragrafın gerçekten yanıtı destekleyip desteklemediğine ilişkin küçük incelemeyi, model puanlarını görmeyen tek bir yapay zekâ değerlendiricisi yaptı. [Kaynak ve alternatif kanıt incelemesi](corpus/README.md)

## İlk deneydeki yanıt-sonu işareti

Modele beş örnek gösterdik. Her örneğin cevabı bir dikey çizgi ve hemen ardından satır sonuyla bitiyordu. Sonra sabit yanıtı ve bulunan paragrafı verip **“Model, cevabı tam bu noktada örnekteki gibi bitirmeye ne kadar hazır?”** sorusunu ölçtük. İki karakteri tek bir token içinde yazabildiği durumlarla önce çizgi, sonra satır sonu yazdığı durumların olasılıklarını topladık. Bu ölçüm modelin token olasılıklarına erişim gerektiriyor. [Yöntem](boundary-results.md)

Güçlü karşılaştırma modeli, aynı paragraf ve aynı biçim altında yanıt sözcüklerinin olasılığını zaten biliyordu. Soruların yarısında kaynağın kaldırıldığı senaryoda tam bitiş olasılığını eklemek Qwen’in Brier hatasını SciQ’da **0,0041**, SQuAD’da **0,0023** azalttı. Llama’da SciQ için düşüş **0,0103** oldu; SQuAD’da tahmin edilen hata **0,0025 arttı** ve bu son farkın güven aralığı sıfırı içerdi. Brier, tahmin edilen doğruluk olasılığı ile gerçekleşen sonuç arasındaki karesel farktır. Küçük değer daha iyidir. Bu dört sonuç, özellikle kontrol yöntemini ve sınanan modeli belirtmenin neden önemli olduğunu gösteriyor. [Eşleştirilmiş farklar](boundary/contrasts.csv)

Daha sıkı deneyde, doğrulayıcıya aynı cevabın **paragraf olmadan** bitiş olasılığını da verdik. Bu durumda Qwen’de metin varken ölçülen bitişin ek kazanımı önceki iki kümede yaklaşık **%89 küçüldü**. Sonra projedeki önceki SciQ deneylerinin hiçbirinde kullanılmamış 256 soru seçtik. Soruları yanıtlamadan önce ana karşılaştırmayı belirledik ve kalibrasyon katsayılarını sabitledik. Qwen 130 soruya referansla tam eşleşen yanıt verdi. Ana karşılaştırmada Brier farkı **−0,00236** çıktı; %95 güven aralığı **[−0,00687, +0,00150]** olduğu için öngördüğümüz iyileşme doğrulanmadı. Paragrafsız bitişi de içeren daha sıkı, ikincil karşılaştırmada fark yalnızca **−0,00044** idi. [Yeni test ve karar ölçütü](confirmation/README.md)

İkincil farkın ilk güven aralığı sıfırın çok az altında bitiyordu. Yeniden örnekleme sayısını 2.000’den 100.000’e çıkarınca aralık **[−0,000963, +0,000017]** oldu. Taze Qwen yanıtlarında kaynağa özel bu küçük kazanç için güçlü bir sonuç çıkaramıyoruz. [Aralık duyarlılığı](confirmation/holdout.py)

Llama yeni soruların 147’sini referansla tam eşleşecek şekilde yanıtladı. Ana karşılaştırmada Brier değişimi −0,00365 [−0,01271, +0,00377], paragrafsız bitişi de hesaba kattığımızda −0,00208 [−0,00666, +0,00149] oldu. Bu modelde de iyileşmenin büyüklüğü belirsiz kaldı. [Önceki kümeler ve yeni soruların karşılaştırması](boundary-confirmation.png)

**Yayın açısından**, aynı yanıtın doğruluğu değişmezken doğrulayıcının ayırt etme gücünün nasıl bozulduğunu ve ortalamanın bu bozulmayı nasıl gizleyebildiğini bir ölçüm makalesi olarak savunurdum. Bitiş işaretini yeni ve genel bir halüsinasyon dedektörü olarak sunmak için kanıt yetersiz. Bir sonraki çalışmada insan değerlendiriciler yanıtın doğruluğunu ve bulunan paragrafın o yanıtı destekleyip desteklemediğini ayrı ayrı etiketlemeli. Aynı cevabı farklı geçerli kaynaklar ve farklı bitiş işaretleriyle yeniden ölçmek, modelin olgusal kanıta mı yoksa metnin biçimine mi tepki verdiğini daha iyi ayırır. [Deney önerisi](next-experiment.md) · [11 çalışmanın literatür incelemesi](../../research/missing-evidence-verification.md)
