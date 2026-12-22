# ADS V2 • 12 dakikalık sunum provası

Hedef süre 12 dakikadır. 15 dakikalık sınır içinde 3 dakika soru ve gecikme payı kalır. 3. slaytta Abdurrahman’ın 9 saniyelik risk demosu, 9. slaytta Asif’in 8 saniyelik perspektif demosu var. PowerPoint slayt gösterisinde görüntüye tıklayın. Risk demosu için yedek olarak harder_challenge_video_v2_islenmis.mp4 dosyasının ilk 9 saniyesini kullanın. Perspektif videosu açılmazsa sarı dörtgenin bir dikdörtgene dönüştüğünü kapak karesi üzerinden anlatın.

**00:00–04:00 · Abdurrahman · 1–5**
**04:00–08:00 · Asif · 6–11**
**08:00–12:00 · Beşşar · 12–17**

## 1 · ADS ile şerit ve engel tespiti · 00:00–00:30  •  Abdurrahman  •  30 sn

Merhaba, biz Abdurrahman, Asif ve Beşşar. Danışmanımız Dr. Öğr. Üyesi Ramin Abbaszadi. Bir motosiklet ön kamerada tam karşımızda belirdiğinde gerçekten bizim şeridimizde mi? Bu soruyu tek kamera kaydıyla nasıl yanıtladığımızı göstereceğiz. Önce engel takibini anlatacağım. Ardından Asif yol geometrisini, Beşşar da şerit doğrulamasını anlatacak.

## 2 · Sunum Akışı · 00:30–00:50  •  Abdurrahman  •  20 sn

Önce motosiklet örneğinde hangi durumda uyarı verdiğimize bakalım. Ardından bu kararı verebilmek için görüntüden metre cinsinden ölçüme nasıl geçtiğimizi göreceğiz. Son bölümde de üç farklı yolda sistemin hangi koşullarda zorlandığını inceleyeceğiz.

## 3 · Problem ve Motivasyon · 00:50–01:50  •  Abdurrahman  •  60 sn

Virajda sürücünün aynı şeritteki motosikleti yan şeritteki bir araçtan ayırması zorlaşabilir. TÜİK’e göre 2025’te Türkiye’de ölümlü veya yaralanmalı kazalara karışan taşıtların yüzde 31,3’ü motosikletti. Bu oran, motosikletlerin kazalara neden olduğunu göstermez. Bizim sorumuz, görüntüdeki motosikletin konumunu nasıl belirleyebileceğimiz.

[9 saniyelik videoyu oynat.]

YOLO’nun çizdiği kutu tek başına şeridi söylemiyor. ByteTrack ile dokuz numaralı motosikleti izledim ve kutunun tabanını şerit sınırlarıyla karşılaştırdım. 92 ve 93 numaralı karelerde uyarı çıktı. Viraj videosunda etiketli 33 engelin 19’unu ise kaçırdık.

## 4 · Amaç ve Hedefler · 01:50–02:50  •  Abdurrahman  •  60 sn

Hedeflerin ilk ikisi şerit sınırlarının güvenilirliğiyle ilgili. İyi ışıkta en az yüzde doksan, gölgede yüzde yetmiş beş doğru kare bekliyoruz. Konum hatası için sınırımız yirmi piksel. Benim sorum şu. Bir engeli doğru bulduğumuzda bizim şeridimizde olup olmadığına da doğru karar veriyor muyuz? Üç videodan toplam yüz elli karede engelleri elle etiketledim. Modelin kutularını bu etiketlerle karşılaştırdım. Viraj videosunda eşleşen on dört nesneden on ikisinin şerit kararını doğru verdik. Yüzde 85,7 ile hedefi geçtik. Ancak bu oranın dışında kalan on dokuz kaçırılmış engel var. İki ölçümü bu yüzden ayrı gösteriyoruz.

## 5 · İlgili Çalışmalar · 02:50–04:00  •  Abdurrahman  •  70 sn

Udacity örneği şerit sınırlarını, YOLO nesne kutularını, ByteTrack ise kareler arasındaki kimlikleri sağlıyor. Ben bu bilgileri ana işlem hattında birleştirdim. Kodda classify_risk fonksiyonu önce nesnenin hangi şeritte olduğunu kontrol ediyor. Yan şeritteki bir araç için uyarı vermiyoruz. Kendi şeridimizdeyse mesafeyi ve çarpışmaya kalan süreyi birlikte değerlendiriyoruz. Örneğin yirmi metre ilerideki araca saniyede on metre yaklaşıyorsak kalan süre iki saniye. Bu kırmızı uyarı için yeterli. Demodaki motosiklette ise yaklaşma hızı negatifti. Uyarıyı tetikleyen, mesafenin on metrenin altında kalmasıydı. Peki tek kamerayla bu mesafeyi nasıl ölçtük? Sözü Asif’e bırakıyorum.

## 6 · Yöntem ve Uygulama · 04:00–04:15  •  Asif  •  15 sn

Şimdi kamera görüntüsünü nasıl metre cinsinden ölçüme çevirdiğimizi göstereceğim. Sağdaki beyaz araçla yeşil alan arasındaki mesafeye bakın. Uzağa doğru perspektif daralıyor.

## 7 · Yöntem ve Sistem Mimarisi · 04:15–05:10  •  Asif  •  55 sn

Kamera görüntüsünde aynı uzunluk uzakta daha az piksel kaplar. Bu yüzden ölçüm için kuş bakışını seçtim. Mercek bozulmasını düzelttikten sonra düz yolda dört nokta belirledim. compute_transform fonksiyonu bu dörtgeni bir dikdörtgene eşliyor. Şerit genişliğinden yatay ölçeği, kesik çizgi boyundan dikey ölçeği hesapladım. Şerit eğrilerini metre cinsine dönüştürdükten sonra radius_of_curvature ile viraj yarıçapını buldum. Aynı dönüşümü araç kutusunun tabanına uyguladığımız için aracın şeritte olup olmadığını da ölçebiliyoruz.

## 8 · Veri Seti ve Kullanılan Teknolojiler · 05:10–05:50  •  Asif  •  40 sn

Udacity’nin üç videosunda toplam 2.943 kare işledik. Kalibrasyonda on beş fotoğraf kullandım. Şerit genişliğini 3,66 metre, kesik çizgi boyunu 3,05 metre kabul ettim. Dağ yolunda kesik çizgi yoktu. Bu yüzden kamera yüksekliğinden ve kaçış noktasından yararlandım. Hazır YOLO11n modelini yeniden eğitmedik. Her videodan elli kareyi elle etiketleyip doğrulamada kullandık.

## 9 · Uygulama ve Demo · 05:50–06:50  •  Asif  •  60 sn

Bu kareyi dağ yolu videosunun otuzuncu saniyesinden aldım. Düz bir kesit bulmak zordu. Sarı dörtgenin alt kenarını araç kaputunu dışarıda bırakacak şekilde seçtim. Şimdi sarı kenarların nasıl değiştiğine bakın.

[9. slayttaki görüntüye bir kez tıkla. Sekiz saniyelik dönüşümü göster.]

Kuş bakışında iki kenar paralel hale geliyor. Bu görüntüde 720 piksel yüksekliğin karşılığı yaklaşık 5,29 metre. Bir piksel dikeyde yaklaşık 7,35 milimetreye denk geliyor. Hesabı kontrol etmek için kesik çizgileri görebildiğim gölgeli yolda iki yöntemi de denedim. Aralarındaki fark yüzde 0,9 çıktı.

## 10 · Sonuçlar ve Değerlendirme · 06:50–07:05  •  Asif  •  15 sn

Şimdi ölçüm hatasını karşılaştıralım. Özellikle yol hızla döndüğünde kuş bakışında görebildiğimiz alan daralıyor. Bu durum sonuçlara nasıl yansıdı?

## 11 · Deneysel Sonuçlar · 07:05–08:00  •  Asif  •  55 sn

Grafikte yatay eksen üç yol koşulunu, dikey eksen kuş bakışındaki ortalama yatay hatayı gösteriyor. Burada daha düşük değer daha iyi. Yeşil sütunlar hareketli ortalama, turuncular Kalman filtresi. İyi ışıkta fark yalnızca 0,1 piksel. Gölgede 0,6 piksel. Dağ yolunda ise ortanca viraj yarıçapı 127 metreye düşüyor. Bu yolda hata 20,9 pikselden 16,9 piksele indi. Dört piksellik fark, en büyük iyileşmenin keskin virajlarda olduğunu gösteriyor. Şimdi sözü Beşşar’a bırakıyorum. Bu ölçümlerin hangi karelerde başarılı sayıldığını kendisi açıklayacak.

## 12 · Hedeflere Ulaşma Durumu · 08:00–09:05  •  Beşşar  •  65 sn

Her videodan eşit aralıklarla elli kare seçtim. Şeritleri elle işaretleyip frame_error fonksiyonuyla her karede tahmin ve etiket arasındaki ortalama yatay farkı ölçtüm. Yirmi pikseli aşmayan kareleri doğru saydım. İyi ışıkta 48, gölgede 45 doğru kareyle hedefleri geçtik. Dağ yolunda parlama yüzünden dokuz karede şeridi biz de göremedik. Kalan 41 karede hareketli ortalamayla 19 doğru kare bulduk. Keskin dönüşlerde çizgiler kuş bakışı alanının dışına taştı. On bir karede şerit genişliği kontrolü ölçümü reddetti. Varsayılan ayarla 20 piksel hedefini aşmamızın nedenlerinden biri buydu. Kalman filtresiyle doğru kare sayısı 22’ye yükseldi. Son satırdaki şerit kararı ise yalnızca eşleşmiş engeller üzerinden hesaplandı.

## 13 · Proje Yönetimi ve Zaman Çizelgesi · 09:05–09:40  •  Beşşar  •  35 sn

Revize önerideki planla GitHub kayıtlarını karşılaştırdık. Ara demo dosyalarını bir gün önce ekledik. V2 testleri 28 Kasım yerine 30 Kasım’da depoya girdi. İlk sunum dosyasını 7 Aralık’ta ekledik ve raporu 16 Aralık’ta güncelledik. Asif geometriyi, ben şerit doğrulamasını, Abdurrahman engel takibini geliştirdi. Her görev için ayrı dal açıp değişiklikleri GitHub üzerinden çekme istekleriyle birleştirdik.

## 14 · Karşılaşılan Zorluklar ve Çözümler · 09:40–10:50  •  Beşşar  •  70 sn

Şeridi bulmak için renk ve kenar bilgilerini birleştiriyorum. İlk karede kayan pencerelerle iki çizgiyi arayıp eğri uyduruyorum. Sonraki karede önce bu eğrilerin çevresine bakıyorum. Yeterli piksel yoksa yeniden geniş alanda arıyorum. Gölge deneyinde aynı elli kareye adımları tek tek ekledim. Kenar filtresi çatlakları da seçti. Kontrast düzeltmesinden sonra 29 doğru kare kalmıştı. Geçmiş kareleri de kullandığımda bu sayı 46’ya çıktı. Virajda ise Kalman hatayı düşürse de sapma ölçümündeki titreşim arttı. Kalman filtresinde her şerit çizgisinin alt, orta ve üst noktalarını takip ettim. Hatalı bir ölçüm geldiğinde son güvenilir konumu korudum. Bu sayede şerit kısa süre kaybolduğunda önceki karelerden yararlanabiliyoruz.

## 15 · Sonuç ve Gelecek Çalışmalar · 10:50–11:35  •  Beşşar  •  45 sn

Virajdaki 33 engelin 19’unu kaçırdık. Bu nedenle yalnızca şerit kararının doğruluğuna bakmak yeterli değil. Aynı görüntülerde daha büyük YOLO modellerinin hızını ve yakalama oranını karşılaştırabiliriz. Şerit tarafında ise dönüşüm noktalarını viraja göre güncelleyebiliriz. Mesafeleri gerçek ölçümlerle doğruladıktan sonra, örneğin bir filo yöneticisinin kamera kayıtlarında riskli anları bulmasına yardımcı olacak bir araç geliştirebiliriz.

## 16 · Kaynakça · 11:35–11:50  •  Beşşar  •  15 sn

Ulusal trafik verisi TÜİK’ten, yol görüntüleri Udacity’den geliyor. Kendi ölçümlerimizi final raporunda, takvimimizi revize öneri ve GitHub kayıtlarında bulabilirsiniz.

## 17 · Teşekkürler · 11:50–12:00  •  Beşşar  •  10 sn

Dinlediğiniz için teşekkür ederiz. Sorularınızı alabiliriz. İsterseniz motosikletin uyarı aldığı kareyi yeniden açabiliriz.
