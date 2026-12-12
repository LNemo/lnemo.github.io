---
layout: post
title: "[Android] 토스 프론트에 안드로이드 올려보기 (feat. Codex)"
date: 2026-12-12
categories: [Project, Android]
tags: [android, toss, lineageos, rockchip, codex]
description: "카드 결제 단말기에 LineageOS 20을 올려보았다."
keywords: [토스 프론트, Toss Front, PLF02WH, LineageOS, RK3399, Android, Magisk]
image:
  path: /assets/img/posts/project/toss-front/cover.png
  alt: "토스 프론트 1.5세대에 안드로이드 올리기 (AI로 제작한 표지)"
comment: true
---

# 토스 프론트에 안드로이드 올려보기

작년 이맘때쯤 [안드로이드 공기계로 홈 서버를 구축해보는 글](/posts/android-termux-server/)을 작성했었습니다.

그때는 스마트폰에서 디스코드 봇을 돌려보았는데요. 이번에 가져온 기기는 **토스 프론트 1.5세대**입니다.

카페에서 결제할 때 카드를 어디에 꽂아야 하나 한 번씩 보게 되는 그 기기 맞습니다

근데 얘도 안드로이드로 돌아간다고 하더라구요.

그러면 여기에 제가 쓰고 싶은 앱들을 깔아서 태블릿처럼 사용할 수 있지 않을까 싶었습니다. 찾아보니 이미 [토스 기기를 개조하는 방법](https://gall.dcinside.com/mgallery/board/view/?id=sunmitechnology&no=20)을 정리해주신 분이 계셨고 심지어 커스텀 롬까지 만들어서 배포하고 계셨습니다.

## 과정

이번에는 Codex에 위의 글들을 던져주고 설치를 도와달라고 해보았습니다.

> 이 시리즈 보고 토스프론트 1.5 설치 도와줘

코드를 작성하는 건 많이 시켜봤는데 연결해 놓은 기기에 OS를 올리는 것도 할 수 있을까 궁금했습니다.

### 환경

- 기종: 토스 프론트 1.5세대 (PLF02WH)
- SoC: Rockchip RK3399
- 저장 공간: 16GB
- 기존 펌웨어 버전: 799
- 설치할 OS: LineageOS 20 (Android 13)

아래는 제 기기에서 진행한 과정입니다. 펌웨어를 기록하고 초기화하는 과정에서 기존 데이터가 지워지니 기종과 백업을 먼저 확인해주세요.

### 준비물

- Windows PC 및 백업할 공간 (약 30GB)
- Micro USB 5핀 데이터 케이블
- 토스 프론트 전원 어댑터
- RKDevTool v3.37
- Rockchip DriverAssistant v5.14
- [RK3399 Loader](https://github.com/radxa/rkbin/blob/b25a6c897f863525bab41f8b963a615faa0d2ec1/bin/rk33/rk3399_loader_v1.30.130.bin)

근데 시작부터 문제가 생겼습니다.

**5핀 케이블이 없었습니다.**

예전에는 그렇게 많이 보이던 게 막상 쓰려고 하니 없네요...

뒤에 C타입 단자가 멀쩡히 있는데 왜 5핀이 필요하냐구요?

뒤에 있는 USB-C는 전원 연결용이고, 아래쪽 덮개를 열어보면 초기화 버튼 옆에 Micro USB 단자가 하나 더 있습니다. 여기에 PC를 연결해주면 됩니다. 충전만 되는 케이블은 인식이 안 되니 데이터 전송이 가능한 케이블을 준비해주세요.

### PC와 연결하기

[준비물](https://gall.dcinside.com/mgallery/board/view/?id=sunmitechnology&no=22)과 [PC 연결 방법](https://gall.dcinside.com/mgallery/board/view/?id=sunmitechnology&no=23)을 참고하였습니다.

1. DriverAssistant로 Rockusb 드라이버 설치
2. RKDevTool 실행
3. 기기의 전원을 분리한 상태에서 Micro USB로 PC와 연결
4. 하단의 초기화 버튼을 누른 상태로 기기 켜기
5. 장치 관리자와 RKDevTool에서 기기 인식 확인

전원 케이블을 연결하면 바로 켜지는 기기도 있고 전원 버튼을 눌러야 켜지는 기기도 있어서 4번은 위 글에서 해당하는 방식으로 진행하면 됩니다.

이때 토스 프론트 화면에는 아무것도 나오지 않습니다. 전원 버튼에 불만 들어오고 화면은 꺼져있는데 PC에서는 기기가 인식이 됩니다.

![RKDevTool의 설정 파일 오류 창과 왼쪽 아래의 Found One MASKROM Device 표시](/assets/img/posts/project/toss-front/rkdevtool-maskrom.jpg)
_일단 켜자마자 에러부터 반겨줍니다..._

가운데 떠 있는 에러는 설정 파일을 불러오지 못했다는 내용이고, 기기가 인식됐는지는 왼쪽 아래에서 확인할 수 있습니다. 제 경우에는 `Found One MASKROM Device`라고 나왔습니다.

### 기존 펌웨어 백업하기

처음에는 그냥 파티션별로 백업을 해두면 되겠거니 했는데 이게 또 그렇게 간단하지가 않았습니다.

[백업 준비 글](https://gall.dcinside.com/mgallery/board/view/?id=sunmitechnology&no=24)을 읽어보니 기본 Loader로 일부 파티션을 읽으면 실제 데이터 대신 `0xCC`만 반환한다고 합니다. 파일이 만들어져도 열어보면 CC CC CC ... 만 들어있을 수 있는 겁니다.

그래서 별도의 Loader를 RAM에 올려서 읽어주었습니다.

![RKDevTool의 Advanced Function 탭에서 Loader를 선택하고 Download를 누른 화면](/assets/img/posts/project/toss-front/rkdevtool-boot.png)
_분명 PC에서 기기로 보내고 있는데 버튼 이름은 Download입니다._

처음부터 16GB를 다 읽기에는 시간이 좀 걸리니 앞부분 16MB만 먼저 백업해서 파티션 정보를 확인했습니다.

[원 글](https://gall.dcinside.com/mgallery/board/view/?id=sunmitechnology&no=25)에서는 파티션별로 추출하는 방법을 설명해주셨는데 저는 eMMC 전체를 먼저 백업하고 백업한 파일에서 각각의 파티션을 추출하였습니다.

![RKDevTool에 표시된 토스 프론트의 파티션 목록과 Export Image Success 메시지](/assets/img/posts/project/toss-front/rkdevtool-backup.jpg)
_전체 백업을 마친 뒤의 화면입니다. 오른쪽 위에 Export Image Success라고 나오네요._

이왕 Codex를 쓰는 김에 백업한 파일을 확인하는 Python 스크립트도 작성하도록 하였습니다.

![eMMC 전체 백업 크기와 14개 파티션의 구조 검증 결과](/assets/img/posts/project/toss-front/backup-check.png)
_제 기기의 백업 검증 결과 중 일부를 정리해보았습니다._

백업한 파일 하나의 크기가 약 14.56GiB였습니다. 파티션은 총 14개였고 파티션 정보가 앞뒤로 동일하게 기록되어 있는지, 각 파티션의 영역이 겹치지는 않는지 등을 확인했습니다.

백업이 제대로 되었는지 확인해보겠다고 다시 복원을 해보기에는 좀 그렇잖아요..?

원본 백업에는 기기 고유 정보가 들어있을 수 있어 따로 보관하였습니다.

### 펌웨어 다운그레이드

제 기기의 펌웨어 버전은 799였는데 이번에는 [프론트1 기기 펌웨어 복구 글](https://gall.dcinside.com/mgallery/board/view/?id=sunmitechnology&no=26)을 참고해서 761 버전의 복구 이미지를 먼저 올렸습니다.

RKDevTool의 Download Image 탭에서 아래 7개 항목을 선택하였습니다.

```text
security.img
uboot.img
dtbo.img
vbmeta.img
boot.img
recovery.img
super.img
```

![RKDevTool에서 순정 761 복구 이미지 7개와 Write by Address를 체크한 화면](/assets/img/posts/project/toss-front/rkdevtool-stock.png)
_한참 밑에 떨어져 있는 super까지 총 7개입니다. 캡처에서 제 PC의 파일 경로는 가렸습니다._

각각의 이미지 경로와 제 기기의 파티션 주소를 확인하고 `Write by Address`를 체크한 뒤 Run을 눌러주었습니다.

기록이 끝나고 PC와 분리한 상태에서 공장 초기화를 진행하였습니다. 부팅하고 나니 와이파이를 선택하라는 화면이 나왔습니다.

근데 여기서는 버전이 안보이더라구요. 일단 초기 설정 화면까지 나오는 것을 확인하고 다음 단계로 넘어갔습니다.

### LineageOS 설치하기

[LineageOS for Toss Devices 배포 글](https://gall.dcinside.com/mgallery/board/view/?id=sunmitechnology&no=39)에서 `20260928.001.zip`을 다운로드하였습니다.

압축을 풀어보면 앞에서 봤던 파일들이 또 나옵니다.

```text
boot.img
recovery.img
super.img
```

이번에는 위의 3개만 선택해주면 됩니다. 앞에서 사용한 순정 펌웨어와 파일명이 동일하니 경로도 같이 확인해줍니다.

PC에 다시 연결하니 이번에는 RKDevTool 왼쪽 아래에 `Found One LOADER Device`라고 나오더라구요. 위 3개의 이미지를 선택하고 `Write by Address`를 체크하여 기록하였습니다.

![RKDevTool에서 boot와 recovery 기록을 마치고 super를 93%까지 기록한 화면](/assets/img/posts/project/toss-front/rkdevtool-lineage.png)
_boot랑 recovery는 금방 끝나고 대부분의 시간을 super에 쓰고 있습니다._

![RKDevTool의 실제 기록 로그에서 boot, recovery, super 순으로 기록하는 과정](/assets/img/posts/project/toss-front/lineage-write.png)
_당시 RKDevTool에 남은 로그입니다. 보기 편하게 시간과 메시지를 나누었습니다._

글을 쓰면서 로그를 다시 봤는데 10시 17분에 시작해서 10시 19분에 끝났습니다.

정작 OS를 올리는 데에는 2분도 안걸렸네요

![LineageOS 부팅 애니메이션의 로고](/assets/img/posts/project/toss-front/lineage-boot.png)
_설치된 롬의 부팅 애니메이션에서 가져온 한 장면_

이 화면이 꽤나 오래 나와서 혹시 무한부팅인가 싶었는데 기다리니 정상적으로 부팅되었습니다.

![토스 프론트에서 실행 중인 LineageOS 홈 화면](/assets/img/posts/project/toss-front/toss-front-home.jpg){: width="320" }
_설치하고 나서 scrcpy로 열어본 토스 프론트의 홈 화면입니다._

### ADB 연결 문제

부팅까지 완료했으니 ADB로 이것저것 해보려고 했는데 연결이 됐다가 끊어졌다가를 반복합니다.

Windows 드라이버도 확인해보고 ADB의 USB 백엔드도 변경해보았습니다. 그러고 나서 PC의 다른 USB 포트에 직접 연결했더니 더 이상 끊어지지 않았습니다.

처음에도 USB 때문에 막혔는데 마지막까지 USB가...

![ADB로 확인한 Toss Front의 LineageOS 20, Android 13, SDK 33과 부팅 완료 상태](/assets/img/posts/project/toss-front/device-check.png)
_실제 토스 프론트에서 adb shell getprop으로 조회한 값들을 정리하였습니다._

카드 결제 단말기에서 안드로이드 13이 돌아갑니다 (!)

### 블루투스 오디오

음악을 재생해보려고 하니 한 가지 더 해줄 게 있었습니다.

제가 설치한 버전에서 프론트 1.5세대의 블루투스 오디오 문제를 해결해주는 [Magisk 모듈](https://gall.dcinside.com/mgallery/board/view/?id=sunmitechnology&no=42)을 올려주신 분이 계셨습니다.

1. Magisk 앱에서 추가 설정을 진행한 후 재부팅
2. Magisk의 슈퍼유저 메뉴에서 Shell 허용 (ADB로 설치하기 위해 사용)
3. `a2dp_32bit_fix.zip` 모듈 설치 후 재부팅
4. 블루투스 기기를 연결하여 음악 재생

![토스 프론트의 Magisk 슈퍼유저 화면에서 셸 권한을 허용한 모습](/assets/img/posts/project/toss-front/magisk-shell.jpg){: width="320" }
_제 기기에서는 Shell이 [SharedUID] 셸로 표시되더라구요._

실제로 소리가 나오는 것까지 확인하였습니다.

![토스 프론트 1.5세대에서 YOASOBI의 たぶん을 재생하는 모습](/assets/img/posts/project/toss-front/toss-front-music.jpg){: width="520" }
_뮤직 플레이어로도 좋습니다._

이렇게 해서 **토스 프론트에 안드로이드 13 올리기 성공!**

## 생각

- 예전에 노트10으로 서버를 열었을 때는 루팅이 안되어 있어 Docker를 못쓰는 게 아쉬웠는데 얘는 벌써 루팅까지 되어있다
- Codex에게 맡겨놓고 저는 케이블을 뺐다 꽂았다 하고 버튼을 누르고 화면에 뭐가 나오는지 알려주었다. 쓰고 보니 제가 주변기기인 것 같기도 하고...
