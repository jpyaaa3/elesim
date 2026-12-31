"""Synthetic preparation declarations for routing tests, never physics evidence."""
import json
from workbench.research.experiments.hug_c.configure import asset_digest,load_mechanism


def preparation_contract():
    presets=load_mechanism().presets
    return dict(schema='elesim-mapper-preparation-envelope',schema_version=1,
                model_sha256=asset_digest(),home_command=list(presets['home']),
                extend_command=list(presets['extend_arm']),clearance_mm=1.,sampling_padding_mm=.1)


def synthetic_mapper(*, blocked='false'):
    # DATA throws so tests only pass when the function kernel is extracted.
    html = '''const DATA=(()=>{throw Error("stored points are forbidden")})();
const rot=()=>{};
function model(q3,q4){if(q3<-25||q4<-25)return {candidates:[]};return {candidates:[{x:q3,y:200-q4,mu:.2,kind:'side',branch:-1}]};}
let current=[];
const CONTACT_OVERLAP_TOL_MM=1;
function collisionGeometry(){return [];}
function selfCollision(){return false;}
function objectCollision(){return false;}
function inverseContactPose(x,y,D,roll,seed){
 const q3=x,q4=200-y;return {q3,q4,c:model(q3,q4).candidates[0]};
}
function muLimit(){}'''
    declaration='const PREPARATION_COLLISION='+json.dumps(preparation_contract())+';\n'
    declaration+='function preparationReport(c,D){return {blocked:'+blocked+',minimum_gap_mm:12,required_clearance_mm:1.1};}\n'
    declaration+='function preparationCollision(c,D){return preparationReport(c,D).blocked;}\n'
    return html.replace('const CONTACT_OVERLAP_TOL_MM=1;','const CONTACT_OVERLAP_TOL_MM=1;\n'+declaration)
