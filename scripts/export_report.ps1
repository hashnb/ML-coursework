param(
    [string]$InputDocx = (Join-Path $PSScriptRoot '..\report\ML Coursework Report.docx'),
    [string]$OutputPdf = (Join-Path $PSScriptRoot '..\report\ML Coursework Report.pdf')
)
$ErrorActionPreference = 'Stop'
$documentPath = [IO.Path]::GetFullPath($InputDocx)
$pdfPath = [IO.Path]::GetFullPath($OutputPdf)
if (-not (Test-Path -LiteralPath $documentPath)) { throw 'Report DOCX is missing.' }
$word = $null
$document = $null
try {
    $word = New-Object -ComObject Word.Application
    $word.Visible = $false
    $word.DisplayAlerts = 0
    $document = $word.Documents.Open($documentPath, $false, $true, $false)
    $document.Repaginate()
    $document.Fields.Update() | Out-Null
    $document.ExportAsFixedFormat($pdfPath, 17)
    Write-Output "Exported report PDF: $pdfPath"
}
finally {
    if ($null -ne $document) {
        $document.Close(0)
        [Runtime.InteropServices.Marshal]::ReleaseComObject($document) | Out-Null
    }
    if ($null -ne $word) {
        $word.Quit()
        [Runtime.InteropServices.Marshal]::ReleaseComObject($word) | Out-Null
    }
}
