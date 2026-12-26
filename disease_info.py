"""
disease_info.py - RiceLens
Informasi 10 kategori pada dataset. Kunci dictionary SAMA PERSIS dengan nama
folder kelas pada dataset (lihat class_names.json).

Seluruh deskripsi ditulis ulang (parafrase) dalam Bahasa Indonesia dari
referensi yang tercantum pada kolom "referensi" tiap kelas. Informasi ini
bersifat edukatif dan BUKAN panduan pengendalian/pengobatan.
"""

DISCLAIMER = (
    "Hasil ini adalah prediksi awal berbasis model CNN dan bukan pengganti "
    "diagnosis ahli pertanian. Untuk memastikan jenis penyakit dan penanganannya, "
    "konsultasikan dengan penyuluh pertanian atau ahli perlindungan tanaman."
)

DISEASE_INFO = {
    "Healthy": {
        "nama": "Daun Sehat",
        "nama_inggris": "Healthy leaf",
        "jenis": "Tanpa gejala",
        "penyebab": "-",
        "ringkas": "Tidak terlihat pola gejala penyakit pada gambar.",
        "deskripsi": (
            "Kategori pembanding pada dataset: daun padi yang tampak hijau merata tanpa "
            "bercak, garis, atau kerusakan yang jelas."
        ),
        "ciri": [
            "Warna daun relatif hijau merata.",
            "Tidak tampak bercak, garis kekuningan, atau bagian daun yang mengering.",
        ],
        "catatan": (
            "Prediksi 'sehat' tidak menjamin tanaman bebas penyakit. Gejala awal, atau gejala "
            "pada bagian lain (pelepah, malai, batang), bisa tidak terlihat pada satu foto daun."
        ),
        "referensi": [],
    },
    "bacterial_leaf_blight": {
        "nama": "Hawar Daun Bakteri (Kresek)",
        "nama_inggris": "Bacterial leaf blight",
        "jenis": "Bakteri",
        "penyebab": "Xanthomonas oryzae pv. oryzae",
        "ringkas": "Garis kekuningan berair dengan tepi bergelombang pada daun.",
        "deskripsi": (
            "Penyakit bakteri pada padi yang menimbulkan garis atau lesi pada helai daun, dapat "
            "membuat daun layu, menggulung, dan mengering."
        ),
        "ciri": [
            "Garis berair hingga kekuningan pada helai daun, biasanya mulai dari ujung atau tepi daun, "
            "lalu memanjang dan melebar dengan tepi bergelombang.",
            "Bercak berair di tepi daun membesar menjadi lesi memanjang yang menguning, lalu mati.",
            "Pada tahap lanjut daun layu dan menggulung; pada serangan berat malai dapat hampa.",
            "Tetesan cairan bakteri dapat keluar dari daun yang terinfeksi dan mengering menjadi kerak.",
        ],
        "catatan": "Kehilangan hasil yang dilaporkan oleh IRRI berkisar 10-50%.",
        "referensi": [
            {"judul": "PhilRice/IRRI - Bacterial Leaf Blight fact sheet",
             "url": "https://dbmp.philrice.gov.ph/CPD/Stemborer/PDF%20files/Bacterial%20Leaf%20Blight%20fact%20sheet.pdf"},
            {"judul": "Purdue CAPS - Bacterial blight (Xanthomonas oryzae pv. oryzae)",
             "url": "https://approvedmethods.ceris.purdue.edu/sheet/2152"},
            {"judul": "Pacific Pests, Pathogens & Weeds - Rice bacterial leaf blight (418)",
             "url": "https://apps.lucidcentral.org/ppp_v9/pdf/web_full/rice_bacterial_leaf_blight_418.pdf"},
            {"judul": "IRRI Crop Genebank Knowledge Base - Bacteria (rice)",
             "url": "https://cropgenebank.sgrp.cgiar.org/index.php/management-mainmenu-433/stogs-mainmenu-238/rice/guidelines/bacteria"},
        ],
    },
    "brown_spot": {
        "nama": "Bercak Cokelat",
        "nama_inggris": "Brown spot",
        "jenis": "Jamur",
        "penyebab": "Bipolaris oryzae (Cochliobolus miyabeanus)",
        "ringkas": "Bercak bulat/oval cokelat dengan pusat lebih terang.",
        "deskripsi": (
            "Penyakit jamur yang dapat menyerang bibit, daun, pelepah, dan malai padi. "
            "Gejalanya berupa bercak cokelat pada daun."
        ),
        "ciri": [
            "Pada bibit: bercak kecil bulat berwarna cokelat kekuningan hingga cokelat.",
            "Pada daun fase anakan: bercak bulat hingga oval, panjang sampai sekitar 10 mm, "
            "cokelat tua hingga keunguan.",
            "Bercak dewasa memiliki pusat cokelat muda sampai keabuan dengan tepi cokelat tua.",
            "Pada gabah dapat muncul bercak 'mata' cokelat dengan pusat lebih terang.",
        ],
        "catatan": "Ukuran dan bentuk bercak bervariasi, dari bintik kecil gelap hingga bercak oval besar.",
        "referensi": [
            {"judul": "Pacific Pests, Pathogens & Weeds - Rice brown leaf spot (427)",
             "url": "https://apps.lucidcentral.org/pppw_v10/text/web_full/entities/rice_brown_leaf_spot_427.htm"},
            {"judul": "Rice Research and Development Institute, Sri Lanka - Brown spot",
             "url": "https://doa.gov.lk/?p=25372"},
        ],
    },
    "leaf_blast": {
        "nama": "Blas Daun",
        "nama_inggris": "Leaf blast",
        "jenis": "Jamur",
        "penyebab": "Magnaporthe oryzae (Pyricularia oryzae)",
        "ringkas": "Bercak belah ketupat/lonjong berujung runcing dengan pusat keabuan.",
        "deskripsi": (
            "Blas padi disebut blas daun bila lesinya terdapat pada daun. Penyakit ini dianggap "
            "sebagai salah satu penyakit padi terpenting di dunia."
        ),
        "ciri": [
            "Bercak lonjong atau belah ketupat, sekitar 5-15 mm x 3-5 mm, dengan tepi gelap.",
            "Bercak berujung runcing dengan pusat keabuan atau keputihan.",
            "Bercak dapat menyatu dan menutupi area daun yang luas; tanaman muda dapat mati "
            "hingga fase anakan.",
            "Pemupukan nitrogen berlebih dapat meningkatkan kerentanan tanaman.",
        ],
        "catatan": "Jamur yang sama juga menyebabkan blas leher (neck blast) pada malai.",
        "referensi": [
            {"judul": "Pacific Pests, Pathogens & Weeds - Rice blast (252)",
             "url": "https://apps.lucidcentral.org/pppw_v10/text/web_full/entities/rice_blast_252.htm"},
            {"judul": "Australian Government - Rice blast disease",
             "url": "https://agriculture.gov.au/sites/default/files/documents/rice-blast-disease.pdf"},
            {"judul": "UC IPM - Rice blast",
             "url": "https://ipm.ucanr.edu/agriculture/rice/rice-blast/"},
        ],
    },
    "leaf_scald": {
        "nama": "Hawar Daun Berzona (Leaf Scald)",
        "nama_inggris": "Leaf scald",
        "jenis": "Jamur",
        "penyebab": "Microdochium oryzae (Monographella albescens)",
        "ringkas": "Lesi berzona cokelat muda-tua dari ujung/tepi daun, tampak seperti terbakar.",
        "deskripsi": (
            "Penyakit jamur yang menyebabkan lesi pada ujung atau tepi daun dan membuat daun tampak "
            "seperti tersiram air panas."
        ),
        "ciri": [
            "Lesi berzona dengan pola selang-seling cokelat muda dan cokelat tua, dimulai dari ujung atau tepi daun.",
            "Lesi yang menyatu menyebabkan sebagian besar helai daun mengering (tampak 'terbakar').",
            "Bagian depan lesi dapat berwarna kuning keemasan; tepi lesi tidak tegas dengan halo lebih terang.",
            "Wabah lebih sering terjadi pada periode curah hujan tinggi.",
        ],
        "catatan": "Gejala awal pada ujung daun dapat mirip dengan penyebab lain, sehingga perlu pengamatan ahli.",
        "referensi": [
            {"judul": "TNAU Agritech Portal - Leaf scald",
             "url": "https://agritech.tnau.ac.in/expert_system/paddy/cpdisleafscald.html"},
            {"judul": "Rice Research and Development Institute, Sri Lanka - Leaf scald",
             "url": "https://doa.gov.lk/rrdi_ricediseases_leafscald"},
            {"judul": "Pestinfo-Wiki - Microdochium albescens",
             "url": "https://wiki.pestinfo.org/wiki/Microdochium_albescens"},
        ],
    },
    "narrow_brown_spot": {
        "nama": "Bercak Cokelat Sempit",
        "nama_inggris": "Narrow brown leaf spot",
        "jenis": "Jamur",
        "penyebab": "Cercospora janseana (Sphaerulina oryzina)",
        "ringkas": "Garis/bercak cokelat sempit memanjang sejajar tulang daun.",
        "deskripsi": (
            "Penyakit jamur yang umumnya muncul menjelang fase matang. Lesinya sempit dan memanjang "
            "pada helai daun, dan dapat juga ditemukan pada pelepah dan gabah."
        ),
        "ciri": [
            "Lesi cokelat muda hingga cokelat tua (kadang kemerahan), memanjang dan sejajar tulang daun.",
            "Ukuran lesi sekitar 2-10 mm x 1-1,5 mm.",
            "Pada varietas rentan lesi dapat menyatu menjadi area nekrotik memanjang.",
            "Serangan cenderung lebih parah saat tanaman mendekati matang.",
        ],
        "catatan": "Mudah tertukar dengan bercak cokelat (brown spot) pada foto; lihat tabel perbedaan di bawah.",
        "referensi": [
            {"judul": "Rice Research and Development Institute, Sri Lanka - Narrow brown leaf spot",
             "url": "https://doa.gov.lk/?p=25430"},
            {"judul": "University of Arkansas Extension - Cercospora Diseases in Rice (FSA2213)",
             "url": "https://www.uaex.uada.edu/publications/pdf/FSA2213.pdf"},
            {"judul": "LSU AgCenter - Cercospora janseana",
             "url": "https://www.lsuagcenter.com/articles/page1732640012604"},
        ],
    },
    "neck_blast": {
        "nama": "Blas Leher Malai",
        "nama_inggris": "Neck blast",
        "jenis": "Jamur",
        "penyebab": "Magnaporthe oryzae (Pyricularia oryzae)",
        "ringkas": "Infeksi tepat di bawah malai; leher malai menghitam dan mudah patah.",
        "deskripsi": (
            "Blas disebut blas leher bila infeksi terjadi pada buku leher di bawah malai. "
            "Penyakit ini sangat merugikan karena memengaruhi pengisian gabah."
        ),
        "ciri": [
            "Infeksi tepat di bawah malai, pada buku leher.",
            "Jaringan di pangkal malai menciut dan menghitam, mudah patah sehingga malai terkulai.",
            "Infeksi dini membuat seluruh malai mati lebih awal, tampak putih dengan gabah hampa.",
            "Infeksi yang lebih lambat menyebabkan pengisian gabah tidak sempurna.",
        ],
        "catatan": "Gejala berada pada malai/leher malai, bukan pada helai daun.",
        "referensi": [
            {"judul": "UC IPM - Rice blast", "url": "https://ipm.ucanr.edu/agriculture/rice/rice-blast/"},
            {"judul": "IRRI Crop Genebank Knowledge Base - Fungi (rice): Blast",
             "url": "https://cropgenebank.sgrp.cgiar.org/index.php/management-mainmenu-434/stogs-mainmenu-238/rice/guidelines/fungi"},
            {"judul": "PhilRice - Major diseases of the rice plant in the Philippines",
             "url": "https://www.philrice.gov.ph/wp-content/uploads/2023/02/Major-diseases-of-the-rice-plant-in-the-Philippines.pdf"},
        ],
    },
    "rice_hispa": {
        "nama": "Hispa Padi (Kerusakan Hama)",
        "nama_inggris": "Rice hispa",
        "jenis": "Hama (serangga)",
        "penyebab": "Dicladispa armigera",
        "ringkas": "Garis/bercak putih sejajar sumbu daun akibat kumbang mengerik daun.",
        "deskripsi": (
            "Berbeda dengan kategori lain, ini adalah kerusakan akibat serangga, bukan penyakit "
            "dari patogen. Kumbang dewasa dan larvanya merusak helai daun."
        ),
        "ciri": [
            "Kumbang dewasa mengerik permukaan atas daun dan menyisakan lapisan bawah, sehingga muncul "
            "garis atau bercak putih sejajar sumbu daun.",
            "Larva menggerek ke dalam daun dan membentuk bintil (blister) dekat ujung daun.",
            "Kumbang dewasa berukuran sekitar 3-5 mm, hitam kebiruan, dengan duri di tubuhnya.",
            "Gulma rumput, pemupukan berlebih, hujan lebat, dan kelembapan tinggi mendukung serangan.",
        ],
        "catatan": "Dimasukkan ke dalam dataset sebagai salah satu kategori kerusakan daun padi.",
        "referensi": [
            {"judul": "Plantix - Rice hispa",
             "url": "https://plantix.net/en/library/plant-diseases/600098/rice-hispa/"},
            {"judul": "e-Agri (kursus entomologi) - Spiny beetle / Rice hispa",
             "url": "https://eagriorg.github.io/eagri50/ENTO331/lecture02/007.html"},
        ],
    },
    "sheath_blight": {
        "nama": "Hawar Pelepah",
        "nama_inggris": "Sheath blight",
        "jenis": "Jamur",
        "penyebab": "Rhizoctonia solani",
        "ringkas": "Bercak berair lonjong abu-abu kecokelatan pada pelepah dekat permukaan air.",
        "deskripsi": (
            "Penyakit jamur tular tanah yang termasuk paling merugikan pada padi, dan dikenal "
            "sebagai penyakit jamur terpenting kedua setelah blas."
        ),
        "ciri": [
            "Gejala awal pada pelepah di atau sedikit di atas permukaan air: bercak berair bulat, "
            "oval, atau lonjong.",
            "Lesi lonjong berwarna abu-abu kecokelatan pada pelepah di pangkal batang.",
            "Bercak awal pucat (hijau pucat hingga putih keabuan) dengan tepi cokelat keunguan sempit.",
            "Tanam rapat dan pemupukan nitrogen tinggi dapat memperparah serangan.",
        ],
        "catatan": "Kehilangan hasil hingga 50% pernah dilaporkan pada kondisi yang sangat mendukung.",
        "referensi": [
            {"judul": "APS Education Center - Rice Sheath Blight",
             "url": "https://apsnet.org/edcenter/pdlessons/Pages/RiceSheath.aspx"},
            {"judul": "University of Missouri Extension - Rice sheath blight (MP646)",
             "url": "https://extension.missouri.edu/publications/mp646"},
            {"judul": "Frontiers in Plant Science (2022) - Rhizoctonia solani pathophysiology",
             "url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC9111526/"},
            {"judul": "NPPC Bhutan - Rice sheath blight",
             "url": "https://pestsofbhutan.nppc.gov.bt/crop-and-pest-identification/diseases/rice-sheath-blight/"},
        ],
    },
    "tungro": {
        "nama": "Tungro",
        "nama_inggris": "Rice tungro disease",
        "jenis": "Virus",
        "penyebab": "Rice tungro bacilliform virus (RTBV) dan Rice tungro spherical virus (RTSV)",
        "ringkas": "Daun menguning-jingga dan tanaman kerdil; ditularkan wereng hijau.",
        "deskripsi": (
            "Penyakit virus yang ditularkan oleh wereng hijau (Nephotettix virescens) "
            "dan menyebabkan perubahan warna daun serta tanaman kerdil."
        ),
        "ciri": [
            "Daun muda berbintik/mosaik, sedangkan daun yang lebih tua menguning hingga kuning-jingga.",
            "Pertumbuhan tanaman kerdil.",
            "Lebih mudah muncul pada lahan yang sudah terinfeksi dan banyak wereng hijau, tanam tidak serempak, "
            "dan tanpa masa bera.",
        ],
        "catatan": (
            "Virus lain dapat menimbulkan gejala kuning-jingga yang mirip tungro, sehingga diagnosis "
            "pasti memerlukan alat diagnostik."
        ),
        "referensi": [
            {"judul": "PhilRice - Major diseases of the rice plant in the Philippines",
             "url": "https://www.philrice.gov.ph/wp-content/uploads/2023/02/Major-diseases-of-the-rice-plant-in-the-Philippines.pdf"},
            {"judul": "TNAU Agritech Portal - Rice tungro virus",
             "url": "https://agritech.tnau.ac.in/crop_protection/rice_diseases/rice_24.html"},
            {"judul": "IRRI - Yellowing syndrome vs tungro (2025)",
             "url": "https://irri.org/news-and-events/news/irri-da-identifies-first-philippine-case-rice-yellowing-syndrome-tungro"},
        ],
    },
}

# Tabel pembeda tiga kategori yang sering tertukar pada hasil pengujian model.
BANDINGKAN_BERCAK = [
    {"kategori": "Bercak Cokelat (brown_spot)",
     "bentuk": "Bulat sampai oval",
     "ukuran": "Hingga sekitar 10 mm",
     "ciri_lain": "Pusat cokelat muda/keabuan, tepi cokelat tua"},
    {"kategori": "Bercak Cokelat Sempit (narrow_brown_spot)",
     "bentuk": "Memanjang (linear), sejajar tulang daun",
     "ukuran": "Sekitar 2-10 mm x 1-1,5 mm",
     "ciri_lain": "Cokelat muda hingga tua; dapat menyatu pada varietas rentan"},
    {"kategori": "Blas Daun (leaf_blast)",
     "bentuk": "Lonjong/belah ketupat berujung runcing",
     "ukuran": "Sekitar 5-15 mm x 3-5 mm",
     "ciri_lain": "Tepi gelap, pusat keabuan atau keputihan"},
]
BANDINGKAN_REFERENSI = [
    "Pacific Pests, Pathogens & Weeds - Rice brown leaf spot (427) dan Rice blast (252)",
    "Rice Research and Development Institute, Sri Lanka - Narrow brown leaf spot",
]


def get_info(class_name):
    """Ambil info kelas; aman bila ada nama kelas yang belum terdaftar."""
    default = {"nama": class_name, "nama_inggris": class_name, "jenis": "-", "penyebab": "-",
               "ringkas": "", "deskripsi": "", "ciri": [], "catatan": "", "referensi": []}
    return {**default, **DISEASE_INFO.get(class_name, {})}
