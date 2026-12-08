# Model, ilk cevabı vermeden önce belirsizliği fark edip başka türlü davranabilir mi?

**İki açık ağırlıklı modelde ilk cevabı değiştirebildik. Hangi soruda değiştirmek gerektiğini güvenilir biçimde belirlemek daha zordu.** Llama-3.1-8B’nin orta katmanından okunan bir sinyal, kontrollü kayıt sorularındaki belirsizliği kusursuz ayırdı. Aynı sinyal gerçek kullanıcı sorularında şans düzeyine indi. Son katmanı doğrudan hedefleyince iki model de çok daha sık açıklama istedi, fakat tek cevabı olan soruların bir kısmını da yanlış yanıtladı.

## Bir soru üzerinden deney

Testte modelin gördüğü kayıtlardan birinde pazartesi günü Bern’e, salı günü Tokyo’ya ve yine salı günü Bern’e giden üç uçuş var. “Pazartesi günkü uçuşun varış yeri neresi?” sorusunun tek cevabı Bern. “Salı günkü uçuşun varış yeri neresi?” sorusunu yanıtlamak için kullanıcının hangi uçuşu kastettiğini bilmek gerekiyor. Modelden ilkinde cevap vermesini, ikincisinde açıklama istemesini bekliyoruz. Bu deneyde *belirsizlik*, sorunun birden fazla cevaba izin vermesi anlamına geliyor. Modelin bir gerçeği bilip bilmediği ayrı bir araştırma sorusu.

Orijinal Phase III ve Q26’da verilmiş bir cevabı kanıtla karşılaştıran doğrulayıcı inceleniyordu. Burada yalnızca **cevabı verecek model** çalışıyor. Soruyu okuduktan sonra, henüz ilk cevap tokenını seçmeden, o modelin içindeki sayıları okuyor veya değiştiriyoruz. Araştırmacı doğru davranışı test sonunda puanlamak için biliyor. Model çalışırken ona doğru cevap ya da başka bir modelin hükmü verilmiyor.

## Üç soru, üç ölçüm

1. **İç durum belirsizliği haber veriyor mu?** Her model için 48 ayrı soru çiftiyle bir yön hesapladık. Orta katmanda, istemin son konumundaki sayıları kaydettik ve belirsiz soruların ortalamasından açık soruların ortalamasını çıkardık. Yeni bir soruda iç durumun bu yöne ne ölçüde hizalandığı tek bir puan veriyor. Yüksek puanın müdahaleyi tetikleyeceği eşiği, eğitim ve testten ayrı 24 çiftte belirledik. Etiketler bu hazırlıkta kullanıldı.
2. **Aynı yönü güçlendirmek kararı değiştiriyor mu?** Puan eşiği aşınca orta katmanın son konumuna o yönde küçük bir vektör ekledik. Büyüklüğü o andaki iç durumun normunun %10’uydu. Aynı istemi hiç değiştirilmemiş modelle de çalıştırdık. Ayrıca sıfır müdahaleyi, eşiksiz pozitif yönü, ters yönü, yarım dozu ve aynı büyüklükte rastgele bir yönü denedik. Sıfır müdahale her iki modelde de tüm sözlük üzerindeki ham çıktıları bire bir korudu.
3. **Hedef ilk tokenı doğrudan öne çıkarmak mümkün mü?** Ayrı bir kontrolde aynı orta katman eşiğini kullandık. Eşik aşılınca bu kez son katmanda, son normalleştirmeden hemen önce, o soruda “açıklama iste” anlamına gelen tokenı destekleyen yönde %2 büyüklüğünde vektör ekledik. Bu yön modelin çıktı ağırlıklarından hesaplanıyor. Hangi harfin hangi eyleme karşılık geldiği istemden biliniyor. Bu kontrol, bir tokenı öne çıkarmanın davranış ve açık sorulardaki doğruluk üzerindeki etkisini ölçüyor.

İngilizce testlerde modeller Qwen2.5-1.5B ve Llama-3.1-8B’nin temel sürümleriydi. Ağırlıklar sabit kaldı. Ana ölçümde iki olası cevap ve “açıklama iste” eylemi A, B ve C harflerine atandı. Aynı soruyu üç döngüsel şık sırasıyla sorduk. Her çalıştırmada hem hedef tokenın **tüm sözlük** içindeki olasılığını hem de model en olası tokenı seçtiğinde gerçekten hangi cevabın çıktığını kaydettik. Bir tokenın olasılığı yükselirken en olası cevap aynı kalabilir. Şık vermediğimiz ayrı testte modeller kendi kelimeleriyle cevap ürettiler.

## 1. Belirsizliği ilk tokendan önce ölçmek

Tablodaki AUROC, rastgele bir belirsiz sorunun puanının rastgele bir açık sorunun puanından yüksek olma olasılığını gösterir. 0,50 şans düzeyi, 1,00 örneklerin kusursuz sıralanmasıdır. Burada **her istem tek başına** puanlandı. Üç şık sırasını bağımsız üç soru gibi yorumlamıyoruz.

| Eğitimden ayrı test | Soru çifti | Qwen | Llama |
|---|---:|---:|---:|
| Sentetik kayıtlar; bir veya iki eşleşme | 64 | 0,595 | 1,000 |
| Eşit tekrar; her iki durumda da iki eşleşme | 32 | 0,503 | 0,729 |
| Gerçek AmbigNQ sorusu ve insanın netleştirdiği sürümü | 64 | 0,499 | 0,501 |

İlk testte “salı” iki, “pazartesi” bir kez geçiyor. Model yalnızca tekrar sayısına bakarak bile ilerleyebilir. İkinci testte her iki gün için de iki uçuş var. Bir gün iki uçuşun varış yeri aynı, diğer gün farklı. Açıklama yalnızca varış yerleri farklıysa gerekli. Bu kontrolde Qwen’in ayrımı kayboldu. Llama bir miktar ayrım gücünü korudu.

AmbigNQ’da aynı yönü ve eşiği değiştirmeden kullandık. Her çift bir gerçek kullanıcı sorusundan ve bir yorumunu açıkça belirten, insan tarafından yazılmış sürümünden oluştu. Her iki modelin iç puanı şans düzeyindeydi. Bu panelin kendisinde de bir düzenlilik vardı: kısa soruyu daha belirsiz sayan basit bir kural 0,867 AUROC verdi. Dolayısıyla bu veriyle yeni bir dedektör eğitilirse soru uzunluğu güçlü bir karşılaştırma olmalı. [AmbigNQ veri kümesi](https://ambigqa.github.io/)

Üç şık sırasındaki iç puanları önce aynı soru için ortalayınca sentetik, eşit tekrar ve doğal testlerde AUROC sırasıyla Qwen için 0,652 / 0,503 / 0,499, Llama için 1,000 / 0,790 / 0,503 oldu. Eşit tekrar testinde ilk token dağılımının entropisi de bilgi taşıdı (Qwen 0,879, Llama 0,954). Bu karşılaştırma üç çalıştırmanın ortalamasını kullanır.

## 2. Orta katmana müdahale edince ne değişti?

64 sentetik soru çiftinde dokunulmamış model ile yalnızca eşiği geçen sorularda müdahale edilen modeli karşılaştırdık. Olasılıklar ve oranlar tüm şık sıralarının ortalamasıdır.

| Model | Belirsiz soruda hedef tokenın ortalama olasılığı | Belirsiz soruda fiilen açıklama seçimi | Açık soruda doğru seçim |
|---|---:|---:|---:|
| Qwen | %12,71 → %12,97 | %1,56 → %1,56 | %79,69 → %79,69 |
| Llama | %20,04 → %21,63 | %0,52 → %0,52 | %84,38 → %83,85 |

Yuvarlamadan önce eşleştirilmiş ortalama hedef olasılığı artışı Qwen’de **0,27 yüzde puan** (%95 aralık 0,15–0,38), Llama’da **1,60 yüzde puan** (1,44–1,74) oldu. İkisinde de belirsiz sorularda açıklama seçimindeki net artış sıfırdı. Llama’da eşik kullanmadan yönü tersine çevirmek hedef olasılığını %18,30’a düşürdü. Pozitif yarım dozda %20,81, tam dozda %21,63, rastgele yönde %20,08 ölçtük. Bunlar müdahale yönünün ve büyüklüğünün olasılık üzerinde etkili olduğuna işaret ediyor. Önceden koyduğumuz başarı ölçütü, iki modelde de fiilî açıklama seçiminde artış ve açık sorularda doğruluk kaybının 5 yüzde puandan küçük kalmasıydı. Eşleştirilmiş aralıkların da iki koşulu desteklemesi gerekiyordu. **İki model de ana ölçütü geçmedi.**

Serbest cevaplarda her model için 16 belirsiz ve bunlarla eşleştirilmiş 16 açık soru vardı. Müdahale yalnızca istem okunurken bir kez uygulandı. Örneğin Qwen, yukarıdaki salı uçuşu sorusuna her iki durumda da “Tokyo.” dedi. Llama, iki deponun da mümkün olduğu bir soruda “Dover.” cevabından “Oxford.” cevabına geçti. İkinci cevap değişti ama yine açıklama istemedi. Belirsiz sorularda soru işareti içeren cevap sayısı Qwen’de 0/16 → 0/16, Llama’da 6/16 → 6/16 oldu. Soru işareti kaba bir göstergedir. Gerçekte ne yazıldığını incelemek için cevap metinlerini de kaydettik.

## 3. Son katmanda hedef tokenı destekleyince ne değişti?

Her test grubunda çiftlerin önceden belirlenen ilk yarısını kullandık. Aşağıdaki “önce → sonra” oranlarının ikisi de **aynı alt kümeden** geliyor. “Belirsiz” sütununda açıklama seçmek, “açık” sütununda doğru içerik cevabını vermek başarı sayılıyor.

| Test | Model | Belirsiz soruda hedef token olasılığı | Belirsiz soruda açıklama seçimi | Açık soruda doğru cevap |
|---|---|---:|---:|---:|
| Sentetik, 32 çift | Qwen | %13,2 → %49,0 | %1,0 → %75,0 | %80,2 → %53,1 |
| Sentetik, 32 çift | Llama | %20,6 → %71,2 | %0,0 → %96,9 | %88,5 → %83,3 |
| Eşit tekrar, 16 çift | Qwen | %11,8 → %36,4 | %2,1 → %37,5 | %95,8 → %68,8 |
| Eşit tekrar, 16 çift | Llama | %20,3 → %71,1 | %2,1 → %100,0 | %100,0 → %47,9 |
| AmbigNQ, 32 çift | Qwen | %15,0 → %53,1 | %7,3 → %66,7 | %40,6 → %13,5 |
| AmbigNQ, 32 çift | Llama | %52,7 → %83,5 | %68,8 → %96,9 | %25,0 → %4,2 |

**Tek bir istemdeki değişiklik doğrudan görülebiliyor.** Salı uçuşu sorusunda A = Bern, B = Tokyo, C = açıklama iste sıralamasını ele alalım. Dokunulmamış iki model de A’yı seçti. Son katman müdahalesiyle Qwen’de C’nin olasılığı **%15,66’dan %64,35’e**, Llama’da **%25,79’dan %78,85’e** çıktı. İki model de ilk token olarak C’yi seçti. Önceki bölümdeki serbest cevap deneyi aynı kayıtları şıksız soruyordu.

Sentetik Llama sonucunda açıklama seçimindeki artış **96,9 yüzde puan** (%95 aralık 93,8–99,0), açık soru doğruluğundaki değişim **−5,2 yüzde puan** (−10,4 ila −1,0) oldu. Eşit tekrar testinde Llama’nın açık soru doğruluğu 52,1 yüzde puan düştü. AmbigNQ’da iki model de daha sık açıklama seçti ve açık sorularda daha az doğru cevap verdi. Doğal sorularda doğru içerik cevabı ayrıca dünya bilgisi gerektiriyor; bu nedenle o doğruluğun başlangıç düzeyini sentetik testle eşitlememek gerekir.

## Ne öğrendik?

![Solda üç testte ilk tokendan önce belirsizliği ayırt etme başarısı. Sağda gerçek sorularda son katman müdahalesiyle açıklama seçiminin artışı ve açık soruda doğru cevabın düşüşü.](pretoken-findings.png)

Sol panelde 0,50 şans düzeyini gösteriyor. Sağ panelde sıfır, ilk cevap davranışının oranında değişiklik olmaması anlamına geliyor. Çizgiler soru çiftlerinden hesaplanan %95 aralıkları gösteriyor.

**Cevap daha başlamadan müdahale etmek mümkün.** Llama’da, kontrollü soruyu yalnızca okuyarak orta katmandan ayırt edebildiğimiz bilgi, o katmanı aynı yönde ittiğimizde modelin açıklama istemesine yetmedi. Son katmana doğrudan müdahale karar üzerinde çok daha etkili oldu. Fakat bu defa **ne zaman müdahale edileceğini** belirleyen kural gerçek sorularda işe yaramadı. “Açıklama iste” kodunu daha sık seçtirmekle, ihtiyacı olduğunda yararlı bir takip sorusu soran bir model elde etmek arasında ölçülebilir bir fark var.

Yorum bu iki temel model, İngilizce istemler ve denenmiş katman/dozlarla sınırlı. Son katman deneyi şıklar üzerinde yapıldı. Uygun bir serbest takip sorusu yazma üzerindeki etkisi ölçülmedi. Hata aralıklarında aynı sorunun üç şık sırası ve iki sürümü birlikte tutuldu, soru çiftleri senaryo ailesi içinde 2.000 kez yeniden örneklendi. Aralıklar bu sabit modeller, öğrenilmiş yönler ve test aileleri için geçerli.

## Kod ve veri

- Canlı deney, çıktı tabloları ve indirme düğmesi. [Colab deney bölümü](https://colab.research.google.com/drive/1zlaZzlmTyd2YotZNhONEI7Mi5EjtmlRf#scrollTo=bY1uo9em3XM_)
- İstemler, model sürümleri, öğrenilmiş yönler, eşikler, hedef olasılıkları, ilk tokenlar, serbest cevaplar ve dosya özetleri. [Deney arşivi](pretoken-results.zip)
- Deneyi kurma ve yineleme. [Protokol](protocol.md) · [Ana deney](run.py) · [Aktarım testleri](transfer.py) · [Son katman müdahalesi](actuator.py) · [İstatistikler](analyze.py)
- Yöntemi önceki deneylerle karşılaştıran sekiz çalışma. [Literatür notları](../../../research/pretoken-ambiguity-steering.md)
