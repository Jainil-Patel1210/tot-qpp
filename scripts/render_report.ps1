param(
    [string]$InputDocx = 'docs/report/IR_Project_Report_Draft.docx',
    [string]$OutputPdf = 'docs/report/IR_Project_Report_Draft.pdf'
)
$ErrorActionPreference = 'Stop'
$workspace = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$source = (Resolve-Path (Join-Path $workspace $InputDocx)).Path
$target = [System.IO.Path]::GetFullPath((Join-Path $workspace $OutputPdf))
if (-not $source.StartsWith($workspace + '\', [System.StringComparison]::OrdinalIgnoreCase) -or
    -not $target.StartsWith($workspace + '\', [System.StringComparison]::OrdinalIgnoreCase)) {
    throw 'Report paths must stay within the project workspace.'
}
$word = $null
$document = $null
$ownsInstance = $false
try {
    $word = New-Object -ComObject Word.Application
    if ($word.Documents.Count -ne 0) { throw 'Expected a separate empty Word instance.' }
    $ownsInstance = $true
    $word.Visible = $false
    $word.DisplayAlerts = 0
    $word.AutomationSecurity = 3
    $document = $word.Documents.Open($source, $false, $false)
    $document.Fields.Update() | Out-Null
    $document.Repaginate()
    $pages = $document.ComputeStatistics(2)
    $document.Save()
    $document.ExportAsFixedFormat($target, 17)
    Write-Output "Rendered with Microsoft Word: $pages pages"
    Write-Output $target
}
finally {
    if ($null -ne $document) {
        $document.Close(0)
        [System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($document) | Out-Null
    }
    if ($null -ne $word -and $ownsInstance) {
        $word.Quit()
        [System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($word) | Out-Null
    }
}
