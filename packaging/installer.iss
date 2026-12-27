; Inno Setup script: turns dist\RAWSorter into dist\RAWSorter-Setup.exe
#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif

[Setup]
AppId={{8F3C2A51-6B7D-4E19-9C0A-2D5E7B4F1A63}
AppName=RAW Sorter
AppVersion={#AppVersion}
AppVerName=RAW Sorter {#AppVersion}
AppPublisher=RAW Sorter
DefaultDirName={autopf}\RAW Sorter
DefaultGroupName=RAW Sorter
DisableProgramGroupPage=yes
; No administrator rights needed; installs for the current user unless you choose all users.
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64
ArchitecturesInstallIn64BitMode=x64
OutputDir=..\dist
OutputBaseFilename=RAWSorter-Setup
SetupIconFile=icon.ico
UninstallDisplayIcon={app}\RAWSorter.exe
UninstallDisplayName=RAW Sorter
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
CloseApplications=yes

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[InstallDelete]
; parts of an older version that this one no longer has
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "..\dist\RAWSorter\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\RAW Sorter"; Filename: "{app}\RAWSorter.exe"
Name: "{autodesktop}\RAW Sorter"; Filename: "{app}\RAWSorter.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\RAWSorter.exe"; Description: "{cm:LaunchProgram,RAW Sorter}"; Flags: nowait postinstall skipifsilent
; In-app updates run this installer silently with /RELAUNCH=1: start the new version afterwards.
Filename: "{app}\RAWSorter.exe"; Flags: nowait; Check: Relaunch

[Code]
function Relaunch: Boolean;
begin
  Result := ExpandConstant('{param:RELAUNCH|0}') = '1';
end;

{ An in-app update: the app has just closed, but helper processes (photo analysis) may still hold its
  files, and the silent installer would give up. Give them a moment, then stop whatever is left. }
function InitializeSetup: Boolean;
var
  Code: Integer;
begin
  if Relaunch then
  begin
    Sleep(2000);
    Exec(ExpandConstant('{sys}\taskkill.exe'), '/F /T /IM RAWSorter.exe', '', SW_HIDE, ewWaitUntilTerminated, Code);
    Sleep(1000);
  end;
  Result := True;
end;

[UninstallDelete]
Type: filesandordirs; Name: "{app}"
