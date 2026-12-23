; The Windows installer: cvlib-setup.exe holds uv, the wheel and installer.py; Python and PyTorch are downloaded while it
; runs. Per user, no administrator. Built by .github/workflows/release.yml:
;   iscc /DVersion=0.2.0 /DFiles=<folder with uv.exe, installer.py, latest.json and the wheel> packaging\windows.iss

#define Root "{localappdata}\cvlib"

[Setup]
AppId={{B7C6D9A2-6E0B-4B53-9C1E-2F6C0B6E9C11}
AppName=cvlib
AppVersion={#Version}
AppPublisherURL=https://github.com/hyouka0904/cvlib
DefaultDirName={localappdata}\cvlib-setup
DisableDirPage=yes
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
OutputBaseFilename=cvlib-setup
OutputDir=.
LicenseFile={#Files}\LICENSE
Compression=lzma2
WizardStyle=modern

[Files]
Source: "{#Files}\uv.exe"; DestDir: "{#Root}"; Flags: ignoreversion uninsneveruninstall
Source: "{#Files}\installer.py"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#Files}\*.whl"; DestDir: "{app}"; Flags: ignoreversion

[Code]
var
  Failed: Boolean;

{ The wizard stays open while a console shows the progress of uv. }
function RunInstaller(): Boolean;
var
  Code: Integer;
  Show: Integer;
begin
  if WizardSilent then Show := SW_HIDE else Show := SW_SHOW;
  Result := Exec(ExpandConstant('{cmd}'),
    ExpandConstant('/C set "UV_PYTHON_INSTALL_DIR={#Root}\python"&& set "UV_CACHE_DIR={#Root}\cache"&& ' +
      '"{#Root}\uv.exe" run --quiet --no-project --no-config --managed-python --python 3.12 "{app}\installer.py" ' +
      '--app --wheel "{app}\cvlib-{#Version}-py3-none-any.whl" || (pause & exit /b 1)'),
    '', Show, ewWaitUntilTerminated, Code) and (Code = 0);
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssPostInstall then begin
    WizardForm.StatusLabel.Caption := 'Downloading Python and PyTorch. This can take some minutes...';
    Failed := not RunInstaller();
    if Failed then
      SuppressibleMsgBox('cvlib was not installed. Check the internet connection and the free disk space, then run this ' +
        'program again.', mbError, MB_OK, IDOK);
  end;
end;

function GetCustomSetupExitCode(): Integer;
begin
  if Failed then Result := 1 else Result := 0;
end;

{ Removes the program first; the user's data in .cvlib stays. }
function InitializeUninstall(): Boolean;
var
  Code: Integer;
  Launcher: String;
begin
  Result := True;
  Launcher := ExpandConstant('{#Root}\bin\cvlib.cmd');
  if FileExists(Launcher) then begin
    Result := Exec(ExpandConstant('{cmd}'), '/C ""' + Launcher + '" self uninstall --yes"', '', SW_HIDE,
      ewWaitUntilTerminated, Code) and (Code = 0);
    if not Result then
      SuppressibleMsgBox('cvlib is still at work. Close it, end its running jobs and try again.', mbError, MB_OK, IDOK);
  end;
end;
