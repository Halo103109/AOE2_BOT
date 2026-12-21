from pathlib import Path, PurePosixPath, PureWindowsPath
import unittest

from tools.native_setup import options, setup

WIN = PureWindowsPath(r'C:\Builds\AB Core')
DEFAULTS = (b'\xef\xbb\xbf; micro defaults\r\n\r\n'
            b'Defence::KILL_RAM_DIST = 5\r\n'
            b'  EnableSoilderMicro=1 ; inline\r\n'
            b'Attack::RANGE = -3\r\n'
            b'Label = fast\r\n')


class SetupTests(unittest.TestCase):
    def test_windows_layout(self):
        got = setup('AB-Core', '1.2', WIN, display=True, strategy='Fast Castle')
        self.assertEqual(got, (
            b'ScriptName = "AB-Core"\nScriptVersion = "1.2"\nAuthor = "AOE2_BOT"\n'
            b'Contact = ""\nStrategyOverride = "Fast Castle"\nDisplayStrategy = "true"\n'
            b'AIScriptFolderAOC = "C:/Builds/AB Core"\nAIScriptFolderWK = "C:/Builds/AB Core"\n'
            b'AIScriptFolderDE = "C:/Builds/AB Core"\n'))

    def test_defaults_and_other_paths(self):
        lines = setup('AB', '1', PurePosixPath('/opt/build/ai/')).decode('ascii').splitlines()
        self.assertEqual(lines[4:7], ['StrategyOverride = ""', 'DisplayStrategy = "false"',
                                      'AIScriptFolderAOC = "/opt/build/ai"'])
        self.assertIn('AIScriptFolderDE = "D:/x/y"',
                      setup('AB', '1', PureWindowsPath('d:/x\\y')).decode())
        native = Path(Path.cwd().anchor, 'Builds', 'AB')  # 本机平台路径，Windows 下为 C:\\...
        self.assertIn('AIScriptFolderWK = "' + native.as_posix() + '"', setup('AB', '1', native).decode())

    def test_rejects_bad_text(self):
        for name in ('', ' AB', 'AB ', 'a"b', 'a\nb', 'a;b', '../x', 'a/b', 'a\\b', 'x..y', 'é'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                setup(name, '1', WIN)
        for kwargs in ({'strategy': 'x"\nAuthor = "evil'}, {'strategy': 'a\rb'}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                setup('AB', '1', WIN, **kwargs)
        with self.assertRaises(ValueError):
            setup('AB', '1"', WIN)
        with self.assertRaises(TypeError):
            setup('AB', '1', WIN, display=1)
        with self.assertRaises(TypeError):
            setup(b'AB', '1', WIN)

    def test_rejects_bad_paths(self):
        bad = [PurePosixPath('build'), PureWindowsPath('build\\x'), PureWindowsPath('C:x'),
               PureWindowsPath('\\rooted'), PureWindowsPath(r'\\server\share\x'),
               PurePosixPath('//server/x'), PureWindowsPath('C:\\'), PurePosixPath('/'),
               PureWindowsPath(r'C:\a\..\b'), PurePosixPath('/a/../b'),
               PurePosixPath('/a\\b'), PureWindowsPath('C:\\a"b'), PureWindowsPath('C:\\a\nb'),
               PureWindowsPath('C:\\a;b'), PureWindowsPath('C:\\a*'), PureWindowsPath('C:\\a:b'),
               PureWindowsPath('C:\\NUL\\x'), PureWindowsPath('C:\\a.\\b'),
               PureWindowsPath('C:\\' + 'a' * 300)]
        for path in bad:
            with self.subTest(path=str(path)), self.assertRaises(ValueError):
                setup('AB', '1', path)
        with self.assertRaises(TypeError):
            setup('AB', '1', 'C:/Builds')


class OptionsTests(unittest.TestCase):
    def test_only_overrides_in_file_order(self):
        got = options(DEFAULTS, {'EnableSoilderMicro': 0, 'Defence::KILL_RAM_DIST': -7})
        self.assertEqual(got, b'Defence::KILL_RAM_DIST = -7\nEnableSoilderMicro = 0\n')
        self.assertEqual(options(DEFAULTS, {}), b'')
        self.assertEqual(options(b'A=+2\n', {'A': 3}), b'A = 3\n')

    def test_rejects_bad_overrides(self):
        bad = [{'Missing': 1}, {'Label': 1}, {'enablesoildermicro': 1},
               {'EnableSoilderMicro': 1, 'enableSoilderMicro': 2}, {'EnableSoilderMicro': True},
               {'EnableSoilderMicro': 1.0}, {'EnableSoilderMicro': '1'}, {'EnableSoilderMicro': 2**31},
               {'EnableSoilderMicro\nX': 1}, {'Attack::RANGE = 1\nX': 1}, {1: 1}]
        for override in bad:
            with self.subTest(override=override), self.assertRaises(ValueError):
                options(DEFAULTS, override)
        with self.assertRaises(TypeError):
            options(DEFAULTS, [('EnableSoilderMicro', 1)])

    def test_rejects_bad_defaults(self):
        bad = [b'A = 1\nA = 2\n', b'A = 1\na = 2\n', b'A 1\n', b'1A = 1\n', b'A:B = 1\n',
               b'A = 1\rB = 2\n', b'A = \xc3\xa9\n', b'A = 1\x00\n', b'\xef\xbb\xbf\xef\xbb\xbfA = 1\n']
        for data in bad:
            with self.subTest(data=data), self.assertRaises(ValueError):
                options(data, {'A': 1})
        with self.assertRaises(TypeError):
            options('A = 1', {'A': 1})


if __name__ == '__main__':
    unittest.main()
