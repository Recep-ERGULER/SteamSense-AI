# Duygu modeli: eski (yalnızca NMS) ve yeni (10 oyun) karşılaştırması

Veri: 57.384 yorum (en az 3 kelime, tekrar eden metinler bir kez). Eğitim 40.168 · doğrulama 8.608 · test 8.608. Skorlar yalnızca hiçbir modelin eğitimde ya da model seçiminde görmediği test kümesinden hesaplandı (eski modelin NMS satırlarının bir kısmını eğitimde görmüş olabileceğini unutmayın).

| Oyun | Test yorumu | Eski macro F1 | Yeni macro F1 | Eski negatif F1 | Yeni negatif F1 | Eski accuracy | Yeni accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tümü | 8.608 | %78.2 | **%88.2** | %65.1 | **%82.3** | %86.0 | %91.1 |
| Helldivers 2 | 1.145 | %80.4 | **%90.2** | %72.1 | **%87.2** | %83.9 | %91.2 |
| Baldur's Gate 3 | 1.236 | %77.6 | **%79.4** | %57.4 | **%60.9** | %95.8 | %96.0 |
| No Man's Sky | 962 | %96.9 | **%88.3** | %94.2 | **%78.5** | %99.2 | %96.5 |
| Dota 2 | 479 | %71.9 | **%81.2** | %58.3 | **%75.4** | %78.5 | %82.9 |
| Elden Ring | 1.047 | %77.0 | **%80.8** | %57.1 | **%64.7** | %94.0 | %94.3 |
| Cyberpunk 2077 | 975 | %79.7 | **%83.0** | %62.2 | **%68.5** | %94.8 | %95.4 |
| Apex Legends | 972 | %60.1 | **%83.6** | %65.8 | **%91.4** | %60.9 | %87.4 |
| Counter-Strike 2 | 899 | %71.3 | **%84.3** | %58.5 | **%80.5** | %77.0 | %85.2 |
| Rust | 601 | %73.5 | **%76.4** | %56.9 | **%63.8** | %83.9 | %83.0 |
| PUBG: Battlegrounds | 292 | %74.8 | **%86.8** | %65.2 | **%83.3** | %78.4 | %87.7 |
