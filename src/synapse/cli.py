import click
from synapse.neurons import summarizer

@click.group()
def cli():
    """🧠 Synapse - Modular AI OS"""
    pass

@cli.command()
def hello():
    """Check if Synapse is working."""
    click.echo("🧠 Synapse is alive!")

@cli.command()
@click.argument("input_text", nargs=-1, required=True)
@click.option("--sentences", "-n", default=3, show_default=True, help="Number of sentences.")
def summarize(input_text, sentences):
    """Summarize text, a file path, or a URL."""
    text = " ".join(input_text)
    try:
        raw = summarizer.get_text(text)                 # <— requires get_text() to exist
        out = summarizer.summarize_text(raw, n_sentences=sentences)
        click.echo("\n📘 Summary:\n")
        click.echo(out)
    except Exception as e:
        click.echo(f"[Error] {e}")
        raise SystemExit(1)

if __name__ == "__main__":
    cli()
