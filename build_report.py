"""Generate a source-backed Japanese project report from saved measurements."""
import json
from pathlib import Path
R=Path(__file__).resolve().parent
s=json.loads((R/'results/summary.json').read_text());t=json.loads((R/'results/timing.json').read_text());a=json.loads((R/'results/trace_audit.json').read_text())
labels={'values':'生値共有のみ','heavy':'v0.17の全記録再生','compact':'v0.18の軽量再生'}
pols={'lbfgsb':'L-BFGS-B','contract_both':'曲率を毎回測定','contract_secant':'曲率履歴更新'}
def pct(p,k):return 100*(t['aggregate']['by_polisher'][p][k]['median_ratio']-1)
lines=['# Spiral Opt v0.18: 固定コンテキストと状態差分による終盤再生','',
'実行日: 2026-11-05。v0.17の実ファイルを継承した実装費用の比較。',
'', '## 結論', '',
f'軽量版はv0.17より全体実時間がケース比の中央値で{-pct("all","compact_vs_heavy"):.2f}%短くなった。一方、生値共有のみの版に対しては{pct("all","compact_vs_values"):+.2f}%で、全体ではまだ遅い。L-BFGS-Bでは{-pct("lbfgsb","compact_vs_values"):.2f}%短い点推定が出たが、研磨器・関数・計測バッチで揺れる。標準を一律に変更しない。',
'1,152対応組で論理経路と実評価列は一致した。局所器の呼出し削減を保ったまま、再利用の管理処理を減らせたが、生値共有だけに対して常に採算が取れるとは確認できない。',
'', '## 1. 変えたこと、変えなかったこと', '',
'旧APIはソースを保持。新API `minimize_compact_terminal_1d()` に限り、終盤に一度、局所器・関数版・単位変換・許容値・境界・差分設定を私有の固定コンテキストへ写す。セッション間の動的キーは開始座標・開始値のbinary64ビットと研磨上限だけ。設定変更は新しいコンテキストを要する。並列操作や外部コールバックからの状態変更には対応しない。',
'以前の局所計算が正常停止、上限未到達、外部検証なし、最良点と値が完全不変だった場合のみ再生する。毎回、元の生値がまだキャッシュに存在し、ビット一致することを再確認。欠落はミス、破損はエラー。予算切れ・改善した計算・失敗した計算を終了済み扱いしない。',
'再生では、局所器や目的関数を呼ばず、要求数・段階費用・微分診断・現在状態・残り枠の差分を反映する。元の座標と値の直列化バイトをハッシュへまとめて投入し、旧経路のハッシュを維持する。ダイジェスト同士の連結ではない。',
'診断の入れ子は数値処理の間だけ私有の読み取り専用参照として共有し、公開結果を返す前に独立した木へ展開する。展開費用も実時間に含む。これを省いた簡易出力モードで勝ったと報告していない。',
'探索幅、乱数、局所法、単位対応、停止閾値、総論理予算、研磨時刻、再投資なしの条件は変えていない。品質は全例 unverified、global_certified=False のまま。',
'', '## 2. 主比較: 仕事量と完全一致', '',
'新しい12基底組×近/遠×粗/細=48関連関数、各4seed、512/1024要求、3研磨器、3方式。計3,456実行、1,152対応組。生成規則・数値コード・集計・計時レシピは新パラメータ生成前にハッシュ固定した。これはセッション内固定で、独立した事前登録ではない。',
'主費用条件は遠い谷＋細かな凹凸、512要求、曲率履歴更新。12関数×4seed=48実行であり、48の独立した問題ではない。',
'', '|方式|終盤の平均局所器実呼出し|終盤の平均実評価|全体の平均実評価|', '|---|---:|---:|---:|']
for m,l in labels.items():
 p=s['primary'][m];lines.append(f'|{l}|{p["mean_tail_solver_invocations"]:.4f}|{p["mean_tail_actual_calls"]:.4f}|{p["mean_actual_calls"]:.4f}|')
lines+=['',f'全1,152組では、生値共有の終盤呼出し3,456回に対し、v0.17も軽量版も1,725回。1,731セッションを再生し、実際の関数評価は3方式とも878,120回で同一。軽量版で追加の関数評価が節約されたわけではない。',
'要求座標・値・phase、最良点更新、候補生成、局所セッション結果、品質欄を含む全論理結果が一致し、実際のバックエンド呼出し列・キャッシュ会計も一致した。新たな最適化成功率・最適性保証を測った試験ではない。',
'[全集計](results/summary.json)・[主結果](results/runs.jsonl.gz)・[独立監査](results/trace_audit.json)。',
'', '## 3. 主な実時間比較', '',
'元の関数＋新パネル先頭2組の4条件=9関数、3研磨器=27ケース。全て512要求・seed0・trace=False。3バッチ×各21回×3方式、計5,103計時。各ケースで順序を固定乱数により交互にし、ウォームアップ、CPU固定、スレッド数1、GC有効。目的関数を人工的に遅くしていない。',
'計時対象は完全なAPI呼出しで、コンテキスト構築、ミス、出力組立、記録の分離、ハッシュを含む。計測中は別の実験・監査を走らせていない。全データ・バッチ別結果・CPU時間も保存した。時間はこのホストの軽い目的関数の記述的測定で、普遍的高速化ではない。',
'', '|研磨器|v0.17 vs 生値共有|軽量版 vs 生値共有|軽量版 vs v0.17|','|---|---:|---:|---:|']
for p,l in [('all','全27ケース'),*pols.items()]:
 lines.append(f'|{l}|{pct(p,"heavy_vs_values"):+.2f}%|{pct(p,"compact_vs_values"):+.2f}%|{pct(p,"compact_vs_heavy"):+.2f}%|')
lines+=['', '数字は各ケースの反復中央値から比を取り、ケース間で中央値を取ったもの。負の値は短縮。異なる比の中央値どうしを引き算して別の比較値にしない。',
f'軽量版はv0.17より27ケース中24ケースで短縮。生値共有だけより短かったのは27中9ケース。軽量版−生値共有のケース範囲は{100*(t["aggregate"]["by_polisher"]["all"]["compact_vs_values"]["min_ratio"]-1):+.2f}%から{100*(t["aggregate"]["by_polisher"]["all"]["compact_vs_values"]["max_ratio"]-1):+.2f}%。不利なケースを除いていない。',
'', '|バッチ|軽量版 vs 生値共有：全ケース中央値|L-BFGS-Bだけ|','|---|---:|---:|']
for b,v in t['by_batch'].items():
 lines.append(f'|{int(b)+1}|{100*(v["by_polisher"]["all"]["compact_vs_values"]["median_ratio"]-1):+.2f}%|{100*(v["by_polisher"]["lbfgsb"]["compact_vs_values"]["median_ratio"]-1):+.2f}%|')
lines += ['', 'L-BFGS-Bの軽量版はバッチ1でわずかに遅く、バッチ2/3では短い。小差を安定した一般優位としない。時系列ホストノイズと構成依存性があり、p値や高信頼の高速化確率は付けていない。',
'![計測結果](results/runtime_comparison.png)',
'[全計時反復](results/timing.json)。前回の関数個体・計測条件とは違うので、v0.17の前回報告と縦比較しない。',
'', '## 4. 結果後のプロファイル診断', '',
'数値コードは変更せず、元の関数・履歴更新を各方式100回実行して呼出しの内訳を取得した。これは主計時後の開発用診断で、プロファイル秒数を速度の主評価へ置き換えない。',
'v0.17では再帰分を含むdeepcopy呼出し30,000、軽量版では1,100。設定の厳密キー化 `_terminal_exact` は15,700から4,400へ減った。局所器の実呼出しはどちらも200。内部設定の固定と記録の扱いにより管理処理は減った。',
'ただし固定コンテキスト作成、元生値の照合、カプセル作成、出力の分離は依然として必要。1回の終盤は3セッションだけで、ヒットは最大2回。小さな局所仕事を省くとき、この立上げ費用を必ず回収できるとは限らない。プロファイルだけで個々の原因の因果寄与を測ったわけでもない。',
'[追加プロファイル](results/profile_diagnostic.json)。',
'', '## 5. 監査と配布', '',
f'- 主比較: {a["runs"]:,}実行、{a["requests"]:,}論理要求、{a["physical_calls"]:,}実目的関数呼出し。',
'- 保存した全要求を独立に再読。キャッシュ値の原出典、元終了セッション、ビット、phase、hash、予算、品質の違反0。',
'- 旧v0.17の保存済み48実行を再現。新パネルから機械的に選んだ216実行を再現。不一致0。再現の評価は主比較に加算しない。',
'- 235テスト通過。旧APIのソース領域を保持し、新APIの符号付きゼロ、固定設定、予算、キャッシュ破損/消去、差分カウンタ、出力の共有解除を検査。',
'- ZIP展開後の235テストと単一ファイルのみの実行確認は `results/extracted_package_check.json` に保存。',
'- 節約分を探索に戻していない。目的関数の決定性と不変性は呼出し側の契約であり自動証明ではない。異なる関数版・設定・実行間へキャッシュを持ち越さない。',
'', '## 採否', '',
'軽量再生は、全記録再生より薄い実験実装として残す。生値共有だけの版が引き続き効率化の標準対照。既存API/既定を自動で変更しない。L-BFGS-Bでの小さな短縮を他の研磨器へ一般化しない。',
'今回は計算経路を変えず実装費用を比較した。目的関数評価数は追加削減しておらず、重い目的関数にすればこの二方式の評価回数差で逆転する、という説明もしない。',
'ソース、比較機、表現の意味、採否履歴を並存させ、速度が上がらない追加層を成功数の低下がないというだけで標準へ昇格させない。',
'', '[API](README.md)・[条件](PROTOCOL.md)・[差分](SOURCE_DIFF.patch)・[公式資料](SOURCES.md)']
(R/'REPORT.md').write_text('\n'.join(lines)+'\n')
(R/'DECISIONS.md').write_text('''# v0.18 decision record

- Keep all prior numerical APIs/defaults unchanged.
- Retain compact replay as explicit optional replacement for heavy session replay.
- Do NOT promote completed-session reuse over raw-value sharing as a universal default.
- Full trace/backend parity passes in all 1152 measured groups; 235 unit tests pass.
- Full-call runtime: median case ratio compact/heavy 0.9652, compact/values 1.0178.
- L-BFGS-B subset shows a small negative runtime delta but not in every batch/case.
- No objective-call reduction beyond value reuse. No reinvestment. No certificate.
- Freeze remains unchanged after timing. Post-outcome profile is diagnostic only.
- Keep one-file runtime and separate comparison/audit machinery.
''')
print('Report written')
