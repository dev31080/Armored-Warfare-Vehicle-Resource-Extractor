"""Fleet audit of stock stowage and opaque grilles. See fleet72_20261224."""

INTACT_FIXES = frozenset("""
AS-90 Ajax Al-Hussein Altay Arjun BM-Oplot BMD-4 BMP-1 BMP-1AM BMP-1P BMP-2 BMT-72-140 Challenger1
Challenger1-Falc FV101-90 FV101-Kastet Gvosdika2S1 K21 K21-XC-8 Kampfpanzer70 Khrizantema-9P157-2
Leopard-Cockerill Leopard1 Leopard2A7-140 Leopard2AV M-95-Degman M2020 PzH2000 SBS-Pindad
Stingray1 Stingray2 T-15 T-15-Kinzhal T-55 T-55-Enigma T-64 T-64A T-72B T-72B3-NoSkin T-72M1
T-72Ural T-80 T-80B T-80BVM T-80UM TAM2-IP Type10 Type79 Type85-IIM Type90 VCAC-Mephisto
VickersVFM5 Wiesel1-HOT
""".split())

WRECK_FIXES = frozenset("""
AMPV-30 AMPV-30-Reaper-LV AMX-10P-PAC90 AMX-13-DCA AS-90 Ajax Altay Arjun BMD-1 BMD-1P BMD-4 BMP-1
BMP-1P BMP-2 BMT-72-140 DFSV EMBT FV101 FV101-90 FV101-Kastet FV107 FV438 FV721 LAV-150 LAV-150-90
LAV-300 Leopard-Cockerill Leopard2A5 Leopard2AV M-95-Degman M108 M109 M109A6 M113-ACAV M2020 M41
M48A3 M60 M60A2 MBT-70 OF-40 OT-64Cobra PT-76 PT-85 Palmaria ST1 Sabre Stingray1 T-72-Wilk T-72B
T-72M1 T-72M4-CZ TAM2-IP Taifun Type10 Type89 Type90 VBL-TOW VBLSWB VCAC-Mephisto Wiesel1-HOT XM1
XM800T
""".split())

GRID_MAPS = frozenset({
    "objects/vehicles/td/pt-85/textures/new/bars/ao_d.dds",
    "objects/vehicles/textures_universal/bars/ao_d.dds",
    "objects/vehicles/textures_universal/lattice/ao_d.dds",
    "objects/vehicles/textures_universal/lattice/ao_d_dam.dds",
    "objects/vehicles/textures_universal/lattice03/ao_d.dds",
    "objects/vehicles/textures_universal/lattice04/ao_d.dds",
    "objects/vehicles/textures_universal/lattice07/ao_d.dds",
})

# Confirmed stock stowage only. Source path -> (CRC32, resolved slot, triangle count).
# The two CGAs contain other vehicle surfaces. Never drop their entire node.
STOWAGE = {
    "objects/vehicles/afv/amx-13-dca/amx-13-dca_noeffect01_turret.cgf":
        (4205538137, 'amx-13-dca_spacedarmor__1__Gear', 949),
    "objects/vehicles/afv/amx-13-dca/amx-13-dca_noeffect02_hull.cgf":
        (3214693026, 'amx-13-dca_spacedarmor__1__Gear', 600),
    "objects/vehicles/afv/bmd-1/bmd-1_noeffect01_turret_bmd-1p.cgf":
        (4157917520, 'bmd-1_spaced_armor__12__Gear', 812),
    "objects/vehicles/afv/bmd-1/bmd-1_noeffect02_turret_bmd-1.cgf":
        (780139277, 'bmd-1_spaced_armor__12__Gear', 884),
    "objects/vehicles/afv/bmd-4/bmd-4_noeffect01_turret_bakhcha-u.cgf":
        (1497766009, 'bmd-4_spaced_armor__12__Gear', 812),
    "objects/vehicles/afv/bmd-4/bmd-4_noeffect02_turret_bakhcha-u.cgf":
        (3596638500, 'bmd-4_spaced_armor__12__Gear', 812),
    "objects/vehicles/afv/bmp-1/bmp-1_noeffect01_turret_bmp-1.cgf":
        (2007635444, 'bmp-1_spacedarmor__12__Gear', 2562),
    "objects/vehicles/afv/bmp-1/bmp-1_noeffect02_turret_bmp-1.cgf":
        (3728449379, 'bmp-1_spacedarmor__12__Gear', 2622),
    "objects/vehicles/afv/bmp-1p/bmp-1p_noeffect01_turret_bmp-1p.cgf":
        (917163111, 'bmp-1p_spacedarmor__12__Gear', 2562),
    "objects/vehicles/afv/bmp-2/bmp-2_noeffect01_turret_bmp-2.cgf":
        (3281780793, 'bmp-2_spacedarmor__12__Gear', 812),
    "objects/vehicles/afv/fv107/fv107_noeffect01_hull.cgf":
        (1716994420, 'fv107_spaced_armor__12__Gear', 312),
    "objects/vehicles/afv/fv107/fv107_noeffect02_hull.cgf":
        (1893691346, 'fv107_spaced_armor__12__Gear', 508),
    "objects/vehicles/afv/fv721-fox/fv721-fox_noeffect_turret_fv721-fox.cgf":
        (944858476, 'fv721-fox_spacedarmor__12__Gear', 1794),
    "objects/vehicles/afv/lav-150/lav-150_noeffect01_hull.cgf":
        (3193054101, 'lav-150_spacedarmor__1__Gear', 300),
    "objects/vehicles/afv/lav-150/lav-150_noeffect02_hull.cgf":
        (414909036, 'lav-150_spacedarmor__1__Gear', 300),
    "objects/vehicles/afv/lav-150/lav-150_noeffect03_hull.cgf":
        (2720394749, 'lav-150_spacedarmor__1__Gear', 600),
    "objects/vehicles/afv/lav-150/lav-150_noeffect04_hull.cgf":
        (120517791, 'lav-150_spacedarmor__1__Gear', 600),
    "objects/vehicles/afv/ot-64-cobra/ot-64-cobra_noeffect01_turret_ot-64-cobra.cgf":
        (2796768008, 'ot-64-cobra_spacedarmor__1__Gear', 526),
    "objects/vehicles/afv/vbl/vblswb_noeffect01_hull.cgf":
        (1545474592, 'vblswb_spacedarmor__12__Gear', 490),
    "objects/vehicles/afv/vbl/vblswb_noeffect02_hull.cgf":
        (174410599, 'vblswb_spacedarmor__12__Gear', 848),
    "objects/vehicles/afv/vbl/vblswb_noeffect03_hull.cgf":
        (1350255368, 'vblswb_spacedarmor__12__Gear', 1875),
    "objects/vehicles/afv/vbl/vblswb_noeffect04_hull.cgf":
        (261039482, 'vblswb_spacedarmor__12__Gear', 848),
    "objects/vehicles/afv/vbl/vblswb_noeffect05_hull.cgf":
        (11404051, 'vblswb_spacedarmor__12__Gear', 490),
    "objects/vehicles/afv/xm800t/xm800t_noeffect01_hull.cgf":
        (3917587744, 'xm800t_spaced_armor__1__Gear', 280),
    "objects/vehicles/lt/fv101/fv101_noeffect01_turret_fv101.cgf":
        (3113467030, 'fv101_spacedarmor__12__Gear', 300),
    "objects/vehicles/lt/fv101/fv101_noeffect02_hull.cgf":
        (2709967831, 'fv101_spacedarmor__12__Gear', 200),
    "objects/vehicles/lt/m41/m41_noeffect01_turret_m41.cgf":
        (3166944653, 'm41_spaced_armor__1__Gear', 176),
    "objects/vehicles/lt/m41/m41_noeffect02_turret_m41.cgf":
        (1755109043, 'm41_spaced_armor__1__Gear', 176),
    "objects/vehicles/lt/pt-76/pt-76_noeffect01_turret_pt-76.cgf":
        (2542366446, 'pt-76_spacedarmor__1__Gear', 846),
    "objects/vehicles/lt/pt-76/pt-76_noeffect02_turret_pt-76.cgf":
        (4189705060, 'pt-76_spacedarmor__1__Gear', 846),
    "objects/vehicles/lt/pt-76/pt-76_noeffect03_turret_pt-76.cgf":
        (1114440397, 'pt-76_spacedarmor__1__Gear', 896),
    "objects/vehicles/lt/pt-76/pt-76_noeffect04_turret_pt-76.cgf":
        (2115989819, 'pt-76_spacedarmor__1__Gear', 846),
    "objects/vehicles/lt/scorpion90/scorpion90_noeffect01_turret_scorpion90.cgf":
        (3087561828, 'scorpion90_spaced_armor__1__Gear', 300),
    "objects/vehicles/lt/scorpion90/scorpion90_noeffect02_hull.cgf":
        (3681898562, 'scorpion90_spaced_armor__1__Gear', 200),
    "objects/vehicles/lt/stingray1/stingray1_noeffect01_turret_lowrecoilforce.cgf":
        (2446181766, 'stingray1_spaced_armor__1__Gear', 300),
    "objects/vehicles/lt/stingray1/stingray1_noeffect02_turret_lowrecoilforce.cgf":
        (3558160041, 'stingray1_spaced_armor__1__Gear', 200),
    "objects/vehicles/lt/stingray1/stingray1_noeffect03_turret_lowrecoilforce.cgf":
        (442968269, 'stingray1_spaced_armor__1__Gear', 242),
    "objects/vehicles/lt/stingray1/stingray1_noeffect04_turret_lowrecoilforce.cgf":
        (1082140619, 'stingray1_spaced_armor__1__Gear', 300),
    "objects/vehicles/lt/stingray1/stingray1_noeffect05_turret_lowrecoilforce.cgf":
        (349171784, 'stingray1_spaced_armor__1__Gear', 300),
    "objects/vehicles/lt/teledynedfsv/teledynedfsv_noeffect01_hull.cgf":
        (3722161590, 'teledynedfsv_spaced_armor__1__Gear', 300),
    "objects/vehicles/lt/teledynedfsv/teledynedfsv_noeffect02_hull.cgf":
        (1157764543, 'teledynedfsv_spaced_armor__1__Gear', 300),
    "objects/vehicles/mbt/leopard2av/leopard2av_noeffect01_turret_leopard2av.cgf":
        (3120426547, 'leopard2av_spacedarmor__1__Gear', 680),
    "objects/vehicles/mbt/m48/m48_noeffect01_turret_m48.cgf":
        (535005237, 'm48_spaced_armor__1__Gear', 176),
    "objects/vehicles/mbt/m48/m48_noeffect02_turret_m48.cgf":
        (713151735, 'm48_spaced_armor__1__Gear', 1410),
    "objects/vehicles/mbt/m48/m48_noeffect03_hull.cgf":
        (2440626107, 'm48_spaced_armor__1__Gear', 308),
    "objects/vehicles/mbt/m60/m60_noeffect02_turret_m60.cgf":
        (176313796, 'm60_spaced_armor__1__Gear', 618),
    "objects/vehicles/mbt/m60a2/m60a2_noeffect01_turret_m60a2.cgf":
        (4240126146, 'm60a2_spaced_armor__1__Gear', 202),
    "objects/vehicles/mbt/m60a2/m60a2_noeffect02_turret_m60a2.cgf":
        (2392033106, 'm60a2_spaced_armor__1__Gear', 128),
    "objects/vehicles/mbt/m60a2/m60a2_noeffect03_turret_m60a2.cgf":
        (3142131922, 'm60a2_spaced_armor__1__Gear', 482),
    "objects/vehicles/mbt/mbt-70/mbt-70_noeffect01_turret_mbt-70.cgf":
        (857445497, 'mbt-70_spacedarmor__1__Gear', 504),
    "objects/vehicles/mbt/mbt-70/mbt-70_noeffect02_turret_mbt-70.cgf":
        (2439597718, 'mbt-70_spacedarmor__1__Gear', 76),
    "objects/vehicles/mbt/mbt-70/mbt-70_noeffect03_turret_mbt-70.cgf":
        (3079722850, 'mbt-70_spacedarmor__1__Gear', 12),
    "objects/vehicles/mbt/mbt-70/mbt-70_noeffect04_turret_mbt-70.cgf":
        (3696329940, 'mbt-70_spacedarmor__1__Gear', 504),
    "objects/vehicles/mbt/of-40/of-40_noeffect01.cgf":
        (4083648118, 'of-40_spacedarmor__1__Gear', 870),
    "objects/vehicles/mbt/of-40/of-40_noeffect02.cgf":
        (450704471, 'of-40_spacedarmor__1__Gear', 900),
    "objects/vehicles/mbt/t-72wilk/t-72wilk--hull.cga":
        (3178639491, 't-72wilk_hull__9__Gear', 1672),
    "objects/vehicles/mbt/xm1/xm1_noeffect01_turret_xm1.cgf":
        (1535615931, 'xm1_spacedarmor__1__Gear', 1562),
    "objects/vehicles/spg/m108/m108_noeffect01_turret_m108.cgf":
        (4220225675, 'm108_spaced_armor__1__Gear', 172),
    "objects/vehicles/spg/m108/m108_noeffect02_turret_m108.cgf":
        (2334897810, 'm108_spaced_armor__1__Gear', 172),
    "objects/vehicles/spg/m109/m109_noeffect01_turret_m60a3.cgf":
        (3319002108, 'm109_spaced_armor__1__Gear', 1266),
    "objects/vehicles/spg/m109/m109_noeffect02_turret_m60a3.cgf":
        (3845553325, 'm109_spaced_armor__1__Gear', 1462),
    "objects/vehicles/spg/m109a6/m109a6_noeffect01_turret_m109a6.cgf":
        (2694096403, 'm109a6_spacedarmor__12__Gear', 488),
    "objects/vehicles/spg/m109a6/m109a6_noeffect02_turret_m109a6.cgf":
        (3503995833, 'm109a6_spacedarmor__12__Gear', 734),
    "objects/vehicles/spg/m109a6/m109a6_noeffect03_turret_m109a6.cgf":
        (2444542347, 'm109a6_spacedarmor__12__Gear', 205),
    "objects/vehicles/spg/palmaria/palmaria_noeffect01_turret_palmaria.cgf":
        (1768734961, 'palmaria_spaced_armor__1__Gear', 316),
    "objects/vehicles/td/amx-10p-pac90/amx-10p-pac90_noeffect01_hull.cgf":
        (3417873488, 'amx-10p-pac90_spaced_armor__1__Gear', 3177),
    "objects/vehicles/td/fv438/fv438_noeffect01_hull.cgf":
        (2402555184, 'fv438_spaced_armor__1__Gear', 88),
    "objects/vehicles/td/fv438/fv438_noeffect02_hull.cgf":
        (3734241826, 'fv438_spaced_armor__1__Gear', 108),
    "objects/vehicles/td/fv438/fv438_noeffect03_hull.cgf":
        (330299492, 'fv438_spaced_armor__1__Gear', 352),
    "objects/vehicles/td/fv438/fv438_noeffect04_hull.cgf":
        (1400480387, 'fv438_spaced_armor__1__Gear', 492),
    "objects/vehicles/td/lav-150-90/lav-150-90_noeffect01.cgf":
        (1609819807, 'lav-150-90_spaced_armor__1__Gear', 300),
    "objects/vehicles/td/lav-150-90/lav-150-90_noeffect02.cgf":
        (2264415124, 'lav-150-90_spaced_armor__1__Gear', 300),
    "objects/vehicles/td/lav-150-90/lav-150-90_noeffect03.cgf":
        (130597517, 'lav-150-90_spaced_armor__1__Gear', 600),
    "objects/vehicles/td/lav-150-90/lav-150-90_noeffect04.cgf":
        (228583993, 'lav-150-90_spaced_armor__1__Gear', 600),
    "objects/vehicles/td/lav-300/lav-300_noeffect01_hull.cgf":
        (1986245774, 'lav-300_spacedarmor__12__Gear', 476),
    "objects/vehicles/td/m113a1/m113a1_noeffect01_hull.cgf":
        (2787485292, 'm113a1_spaced_armor__1__Gear', 172),
    "objects/vehicles/td/m113a1/m113a1_noeffect02_hull.cgf":
        (1999756727, 'm113a1_spaced_armor__1__Gear', 172),
    "objects/vehicles/td/taifunii/taifunii_noeffect01_hull.cgf":
        (1581960617, 'taifunii_spaced_armor__12__Gear', 280),
    "objects/vehicles/td/wiesel1tow/wiesel1tow_noeffect01_hull.cgf":
        (2274063709, 'wiesel1tow_spacedarmor__12__Gear', 202),
    "objects/vehicles/td/wiesel1tow/wiesel1tow_noeffect02_hull.cgf":
        (3458008128, 'wiesel1tow_spacedarmor__12__Gear', 202),
    "objects/vehicles/td/zbl-09/st1--st1.cga":
        (4109816932, 'st1_hull__9__Gear', 430),
}
