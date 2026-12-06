from pathlib import Path

import typer
import yaml
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from src.agents.graph import build_pipeline
from src.modeling.predictor import verify_live_predictions

app = typer.Typer(help="CWT HKEX & KRX Sentiment Price Prediction Agent")
console = Console()


@app.command()
def run(
    use_cache: bool = typer.Option(
        False,
        "--use-cache",
        help="Reuse cached raw Apify/Exa/LLM snapshots for fast reproducible runs",
    ),
):
    """Run the full 5-node LangGraph pipeline and build the interactive HTML report."""
    load_dotenv()
    universe = yaml.safe_load(Path("config/universe.yaml").read_text(encoding="utf-8"))
    graph = build_pipeline()

    mode = "CACHED REPRODUCIBLE MODE" if use_cache else "LIVE INGESTION MODE"
    console.print(f"[bold cyan]Starting CWT Multi-Exchange Sentiment Agent ({mode})...[/bold cyan]")
    result = graph.invoke({"universe": universe, "use_cache": use_cache})

    # Table 1: Ticker Leaderboard
    lead = Table(title="Exchange Sentiment & n+1 Forecast Summary")
    for col in ("Exch", "Ticker", "Price", "Posts", "Soc Sent", "News", "Dir", "Agent", "Pred n+1"):
        lead.add_column(col)
    for s in sorted(result["summaries"], key=lambda x: (x["exchange"], -x["social_mentions_10d"])):
        lead.add_row(
            s["exchange"],
            s["ticker"],
            f"{s['current_price']}",
            str(s["social_mentions_10d"]),
            f"{s['weighted_sentiment']:+.2f}",
            f"{s['news_sentiment']:+.2f}",
            s["direction"],
            s["agent_position"],
            f"{s['predicted_price_n1']} ({s['predicted_return_n1']*100:+.2f}%)",
        )
    console.print(lead)

    # Table 2: Walk-Forward Validation
    wf = Table(title="Walk-Forward Out-of-Sample Metrics (5 Expanding Folds)")
    for col in ("Model", "RMSE", "MAE", "Dir Acc %", "Spearman IC", "Sharpe"):
        wf.add_column(col)
    for name, m in result["metrics"].items():
        wf.add_row(
            name,
            str(m["rmse"]),
            str(m["mae"]),
            f"{m['directional_accuracy_pct']}%",
            str(m["spearman_ic"]),
            str(m["annualized_sharpe"]),
        )
    console.print(wf)

    console.print(f"[bold green]Forecast logged:[/bold green] {result['forecast_path']}")
    console.print(f"[bold green]Visual report ready:[/bold green] {result['report_path']}")


@app.command()
def verify_n1(
    forecast_file: Path = typer.Argument(..., help="Path to data/predictions/forecast_YYYY-MM-DD.json"),
):
    """Verify a locked forecast JSON against actual next-day market closes."""
    df = verify_live_predictions(forecast_file)
    console.print(df.to_string(index=False))
    hit_rate = df["direction_hit"].mean() * 100.0
    mean_ape = df["abs_pct_error"].mean()
    console.print(f"\n[bold green]Live n+1 Directional Accuracy:[/bold green] {hit_rate:.1f}% | [bold cyan]Mean Abs % Error:[/bold cyan] {mean_ape:.2f}%")
    console.print("[dim]Tip: Re-run `python main.py run --use-cache` to embed this verification table into reports/index.html[/dim]")


if __name__ == "__main__":
    app()