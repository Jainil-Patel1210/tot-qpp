param([string]$PresentationFile = 'docs/presentation/IR_Project_Presentation_Final.pptx')
$ErrorActionPreference = 'Stop'
$deckPath = (Resolve-Path -LiteralPath $PresentationFile).Path
$renderPath = Join-Path (Get-Location) '.cache/presentation-build/rendered'
New-Item -ItemType Directory -Path $renderPath -Force | Out-Null
$pdfPath = [System.IO.Path]::ChangeExtension($deckPath, '.pdf')
$powerPoint = New-Object -ComObject PowerPoint.Application
$deck = $null
try {
    $deck = $powerPoint.Presentations.Open($deckPath, $true, $false, $false)
    $deck.SaveAs($pdfPath, 32)
    $deck.Export($renderPath, 'PNG', 1280, 720)
    Write-Output "Exported $($deck.Slides.Count) slides and PDF"
} finally {
    if ($null -ne $deck) { $deck.Close() }
    $powerPoint.Quit()
    [void][Runtime.InteropServices.Marshal]::ReleaseComObject($powerPoint)
}
