# EleSim 로봇팔 연구 보존본 · 2027년 1월

이 브랜치는 데이터 보관용이다. main에 병합하거나 배포하지 않는다. main의 docs/arm-codex-handoff.md에서 복원 절차를 읽는다.
779개 선별 자료을 담았다. SHA256SUMS는 보관된 자료의 해시이며 SOURCE.tsv는 원본 해시다.
기존 폴더를 덮어쓰지 말고 빈 공간에서 sha256sum -c SHA256SUMS로 검사한다. map.json.gz는 gzip으로 풀면 원본과 동일하다.
절대경로를 상대경로로 바꾼 JSON 11건은 원본 해시와 다르다. 과거 manifest의 경로는 당시 배치를 설명하는 기록이다.
파일명만 남은 .pt.curriculum.json은 가중치가 아니다. 유일한 PT는 구형 역PPO 학습 기록이다.
현재 실물이나 새 장착으로 보내지 않는다. 보행·SLAM·개인 설정은 대상에서 제외했다.
