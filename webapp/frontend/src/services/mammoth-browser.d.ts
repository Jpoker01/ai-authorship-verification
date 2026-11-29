//the browser bundle has the same API as the package, which ships types only for its main entry
declare module 'mammoth/mammoth.browser.js' {
  import mammoth from 'mammoth';
  export default mammoth;
}