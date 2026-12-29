# Luong nuoc tuoi cho tung loai hoa.
#
# - "cach": cach tuoi, lay theo nguon ghi ben canh.
# - Khong nguon nao cho so ml co dinh, vi con tuy co chau. So ml o day la UOC TINH cua nhom:
#       ml moi lan = the tich dat trong chau x phan nuoc cay da dung / (1 - 0.15)
#   0.15 la phan nuoc chay ra day chau (cac tai lieu khuyen nong My khuyen 10-20%).
#   Phan nuoc da dung (nhom tu chon): dat con am 0.10, kho mat 0.15, kho han 0.25.
# - "moi" (bao lau tuoi 1 lan) la goi y cho chau ngoai nang, mua nong. Luon kiem tra dat truoc khi tuoi.

import math

AM, KHO_MAT, KHO_HAN = 0.10, 0.15, 0.25
NC = "https://plants.ces.ncsu.edu/plants/"
UW = "https://hort.extension.wisc.edu/articles/"

TUOI = {
    'Helianthus annuus':       ('Hướng dương', KHO_MAT, 'mỗi ngày', 'Giữ đất ẩm, thoát nước tốt', NC + 'helianthus-annuus/'),
    'Nelumbo nucifera':        ('Sen', None, '', 'Trồng ngập nước: luôn giữ nước ngập mặt bùn', NC + 'nelumbo-nucifera/'),
    'Hibiscus rosa-sinensis':  ('Dâm bụt', KHO_MAT, 'mỗi ngày', 'Rễ luôn ẩm; trời nóng tưới hằng ngày', NC + 'hibiscus-rosa-sinensis/'),
    'Catharanthus roseus':     ('Dừa cạn', KHO_MAT, '2 ngày', 'Đất ẩm, thoát nước; chịu hạn khá', NC + 'catharanthus-roseus/'),
    'Tagetes erecta':          ('Cúc vạn thọ', KHO_MAT, '1-2 ngày', 'Giữ đất ẩm đều, thoát nước tốt', NC + 'tagetes-erecta/'),
    'Portulaca grandiflora':   ('Mười giờ', KHO_HAN, '3-4 ngày', 'Chịu hạn tốt, để đất khô rồi mới tưới', NC + 'portulaca-grandiflora/'),
    'Anthurium andraeanum':    ('Hồng môn', KHO_MAT, '4-7 ngày', 'Tưới khi 2-3 cm đất mặt đã khô', NC + 'anthurium-andraeanum/'),
    'Adenium obesum':          ('Sứ Thái', KHO_HAN, '5-7 ngày', 'Để đất khô giữa hai lần tưới; cây nghỉ thì giảm', NC + 'adenium-obesum/'),
    'Plumeria rubra':          ('Hoa đại (sứ)', KHO_HAN, '4-7 ngày', 'Để đất khô giữa hai lần tưới, tránh thối rễ', UW + 'plumeria/'),
    'Euphorbia milii':         ('Xương rồng bát tiên', KHO_HAN, '5-7 ngày', 'Tưới đẫm rồi để đất khô mới tưới tiếp', UW + 'crown-of-thorns-euphorbia-milii/'),
    'Calopogon tuberosus':     ('Phong lan Bắc Mỹ', AM, 'mỗi ngày', 'Lan đầm lầy: đất luôn ẩm đến ướt', NC + 'calopogon-tuberosus-var-tuberosus/'),
    'Corallorhiza maculata':   ('Lan san hô lốm đốm', None, '', 'Lan rừng sống nhờ nấm, không trồng chậu', NC + 'corallorhiza-maculata/'),
    'Cypripedium acaule':      ('Lan hài không cuống', AM, '2 ngày', 'Đất ẩm, thoát nước tốt', NC + 'cypripedium-acaule/'),
    'Cypripedium parviflorum': ('Lan hài hoa nhỏ', AM, '2 ngày', 'Đất ẩm, nhiều mùn, thoát nước tốt', NC + 'cypripedium-parviflorum/'),
    'Epipactis palustris':     ('Lan đầm lầy', AM, 'mỗi ngày', 'Luôn ẩm, không để khô, không úng', 'https://www.gardenia.net/plant/epipactis-palustris'),
}


def the_tich_chau(duong_kinh_cm):
    """The tich dat (lit): chau cao bang duong kinh, dat day 80%, hinh non cut coi nhu tru x 0.8"""
    return math.pi * (duong_kinh_cm / 2) ** 2 * duong_kinh_cm * 0.8 * 0.8 / 1000


def goi_y_tuoi(loai, duong_kinh_cm=20):
    """Tra ve (ten tieng Viet, dong luong nuoc, dong cach tuoi)"""
    viet, phan, moi, cach, _ = TUOI[loai]
    if phan is None:
        return viet, '', cach
    ml = the_tich_chau(duong_kinh_cm) * 1000 * phan / (1 - 0.15)
    ml = int(round(ml / 50.0) * 50) or 50
    return viet, 'Tưới ~%d ml / lần, %s' % (ml, moi if moi.startswith('mỗi') else 'mỗi ' + moi), cach


if __name__ == "__main__":
    for ten in TUOI:
        print("%-25s" % ten, *goi_y_tuoi(ten), sep=" | ")
