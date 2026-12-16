"""Optional stdio LSP service. Never import or execute workspace documents."""

from .editor import SourceIndex


def create_server():
    try:
        from lsprotocol import types as lsp
        from pygls.lsp.server import LanguageServer
    except ImportError as error:
        raise RuntimeError('Editor support requires the optional dependency: pip install armv9-kernel-system[editor]') from error

    server = LanguageServer('armv9-kernel-system', '0.1.0')
    documents = {}

    def mapped(document, span):
        region = lsp.Range(lsp.Position(span[0], span[1]), lsp.Position(span[2], span[3]))
        return document.position_codec.range_to_client_units(document.lines, region)

    def refresh(uri):
        document = server.workspace.get_text_document(uri)
        index = SourceIndex(document.source)
        documents[uri] = (document, index)
        server.text_document_publish_diagnostics(lsp.PublishDiagnosticsParams(
            uri=uri, version=document.version, diagnostics=[lsp.Diagnostic(
                range=mapped(document, f.span), message=f.message, severity=lsp.DiagnosticSeverity(f.severity),
                source='aks', code=f.code) for f in index.findings]))

    @server.feature(lsp.TEXT_DOCUMENT_DID_OPEN)
    def opened(params: lsp.DidOpenTextDocumentParams):
        refresh(params.text_document.uri)

    @server.feature(lsp.TEXT_DOCUMENT_DID_CHANGE)
    def changed(params: lsp.DidChangeTextDocumentParams):
        if params.text_document.uri in documents:
            refresh(params.text_document.uri)

    @server.feature(lsp.TEXT_DOCUMENT_DID_CLOSE)
    def closed(params: lsp.DidCloseTextDocumentParams):
        documents.pop(params.text_document.uri, None)
        server.text_document_publish_diagnostics(lsp.PublishDiagnosticsParams(uri=params.text_document.uri, diagnostics=[]))

    def at(params):
        entry = documents.get(params.text_document.uri)
        if entry is None:
            return None
        document, index = entry
        position = document.position_codec.position_from_client_units(document.lines, params.position)
        return document, index, position.line, position.character

    @server.feature(lsp.TEXT_DOCUMENT_HOVER)
    def hover(params: lsp.HoverParams):
        entry = at(params)
        if entry is None:
            return None
        document, index, line, column = entry
        result = index.hover(line, column)
        if result is None:
            return None
        return lsp.Hover(contents=lsp.MarkupContent(kind=lsp.MarkupKind.PlainText,
            value=result['detail'] + '\n\n' + result['documentation']), range=mapped(document, result['span']))

    @server.feature(lsp.TEXT_DOCUMENT_COMPLETION, lsp.CompletionOptions(trigger_characters=['.']))
    def completion(params: lsp.CompletionParams):
        entry = at(params)
        if entry is None:
            return []
        document, index, line, column = entry
        # Completing an unfinished member often makes the whole Python module
        # unparsable. Insert only a placeholder in memory to recover its imports.
        if index.tree is None:
            lines = document.source.splitlines(keepends=True)
            if 0 <= line < len(lines):
                lines[line] = lines[line][:column] + '__aks_completion__' + lines[line][column:]
                recovered = SourceIndex(''.join(lines))
                if recovered.tree is not None:
                    index.modules, index.imports = recovered.modules, recovered.imports
        return [lsp.CompletionItem(label=row['label'], detail=row['detail'],
            documentation=lsp.MarkupContent(kind=lsp.MarkupKind.PlainText, value=row['documentation']),
            text_edit=lsp.TextEdit(range=mapped(document, row['span']), new_text=row['label']))
            for row in index.complete(line, column)]

    @server.feature(lsp.TEXT_DOCUMENT_DEFINITION)
    def definition(params: lsp.DefinitionParams):
        entry = at(params)
        if entry is None:
            return None
        document, index, line, column = entry
        span = index.definition(line, column)
        return lsp.Location(uri=params.text_document.uri, range=mapped(document, span)) if span else None

    @server.feature(lsp.TEXT_DOCUMENT_DOCUMENT_SYMBOL)
    def symbols(params: lsp.DocumentSymbolParams):
        entry = documents.get(params.text_document.uri)
        if entry is None:
            return []
        document, index = entry
        return [lsp.DocumentSymbol(name=f.name, kind=lsp.SymbolKind.Function,
            detail='AKS kernel', range=mapped(document, index.span(f)),
            selection_range=mapped(document, index.name_span(f))) for f in index.functions]

    return server


def main(argv=None):
    import argparse
    import sys
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    try:
        server = create_server()
    except RuntimeError as error:
        print(error, file=sys.stderr)
        raise SystemExit(2) from error
    server.start_io()


if __name__ == '__main__': main()
