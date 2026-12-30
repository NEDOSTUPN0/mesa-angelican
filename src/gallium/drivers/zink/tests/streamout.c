#define GL_GLEXT_PROTOTYPES
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GL/glcorearb.h>
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void
check_extension(const char *name)
{
   GLint count;
   glGetIntegerv(GL_NUM_EXTENSIONS, &count);
   for (int i = 0; i < count; i++)
      if (!strcmp((const char *)glGetStringi(GL_EXTENSIONS, i), name))
         return;
   fprintf(stderr, "Missing extension: %s\n", name);
   abort();
}

static void
attach(GLuint program, GLenum stage, const char *source)
{
   GLuint shader = glCreateShader(stage);
   glShaderSource(shader, 1, &source, NULL);
   glCompileShader(shader);
   GLint ok;
   glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
   if (!ok) {
      char log[4096];
      glGetShaderInfoLog(shader, sizeof(log), NULL, log);
      fprintf(stderr, "%s\n", log);
   }
   assert(ok);
   glAttachShader(program, shader);
   glDeleteShader(shader);
}

int
main(void)
{
   EGLDisplay dpy = eglGetDisplay(EGL_DEFAULT_DISPLAY);
   assert(eglInitialize(dpy, NULL, NULL));
   assert(eglBindAPI(EGL_OPENGL_API));
   EGLContext ctx = eglCreateContext(dpy, EGL_NO_CONFIG_KHR, EGL_NO_CONTEXT, NULL);
   assert(eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx));
   assert(strstr((const char *)glGetString(GL_RENDERER), "zink"));
   check_extension("GL_ARB_tessellation_shader");
   check_extension("GL_ARB_viewport_array");
   GLuint prog = glCreateProgram();
   attach(prog, GL_VERTEX_SHADER,
          "#version 430\nlayout(location=0) in vec4 pos;\n"
          "void main() { gl_Position = pos; }");
   attach(prog, GL_GEOMETRY_SHADER,
          "#version 430\nlayout(points) in; layout(points, max_vertices=1) out;\n"
          "flat out int value;\n"
          "void main() { gl_Position = gl_in[0].gl_Position;"
          "gl_Layer = gl_PrimitiveIDIn; value = 7 + gl_PrimitiveIDIn;"
          "EmitVertex(); EndPrimitive(); }");
   attach(prog, GL_FRAGMENT_SHADER,
          "#version 430\nflat in int value; out int color;\n"
          "void main() { color = value; }");
   const char *varying = "value";
   glTransformFeedbackVaryings(prog, 1, &varying, GL_INTERLEAVED_ATTRIBS);
   glLinkProgram(prog);
   GLint linked;
   glGetProgramiv(prog, GL_LINK_STATUS, &linked);
   assert(linked);
   glUseProgram(prog);
   GLuint tex, fbo, buffers[2], vao, queries[2];
   glGenTextures(1, &tex);
   glBindTexture(GL_TEXTURE_2D_ARRAY, tex);
   glTexStorage3D(GL_TEXTURE_2D_ARRAY, 1, GL_R32I, 1, 1, 2);
   glGenFramebuffers(1, &fbo);
   glBindFramebuffer(GL_FRAMEBUFFER, fbo);
   glFramebufferTexture(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, tex, 0);
   assert(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
   glViewport(0, 0, 1, 1);
   glGenVertexArrays(1, &vao);
   glBindVertexArray(vao);
   glGenBuffers(2, buffers);
   glBindBuffer(GL_ARRAY_BUFFER, buffers[0]);
   const float positions[4] = {0};
   glBufferData(GL_ARRAY_BUFFER, sizeof(positions), positions, GL_STATIC_DRAW);
   glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, NULL);
   glEnableVertexAttribArray(0);
   GLuint feedback;
   glGenTransformFeedbacks(1, &feedback);
   glBindTransformFeedback(GL_TRANSFORM_FEEDBACK, feedback);
   glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, 0, buffers[1]);
   glBufferData(GL_TRANSFORM_FEEDBACK_BUFFER, 32, NULL, GL_DYNAMIC_READ);
   glGenQueries(2, queries);
   glBeginQuery(GL_PRIMITIVES_GENERATED, queries[0]);
   glBeginQuery(GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN, queries[1]);
   glBeginTransformFeedback(GL_POINTS);
   glDrawArrays(GL_POINTS, 0, 2);
   glEndTransformFeedback();
   glEndQuery(GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN);
   glEndQuery(GL_PRIMITIVES_GENERATED);
   GLuint generated, written;
   glGetQueryObjectuiv(queries[0], GL_QUERY_RESULT, &generated);
   glGetQueryObjectuiv(queries[1], GL_QUERY_RESULT, &written);
   int values[2], layers[2];
   glGetBufferSubData(GL_TRANSFORM_FEEDBACK_BUFFER, 0, sizeof(values), values);
   glGetTexImage(GL_TEXTURE_2D_ARRAY, 0, GL_RED_INTEGER, GL_INT, layers);
   assert(glGetError() == GL_NO_ERROR);
   printf("generated %u written %u values %d %d layers %d %d\n",
          generated, written, values[0], values[1], layers[0], layers[1]);
   assert(generated == 2 && written == 2);
   assert(values[0] == 7 && values[1] == 8);
   assert(layers[0] == 7 && layers[1] == 8);
   glBindTransformFeedback(GL_TRANSFORM_FEEDBACK, 0);
   GLuint storage, captured_buffer;
   glGenBuffers(1, &captured_buffer);
   glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, 0, captured_buffer);
   glBufferData(GL_TRANSFORM_FEEDBACK_BUFFER, 32, NULL, GL_DYNAMIC_READ);
   glGenTextures(1, &storage);
   glBindTexture(GL_TEXTURE_2D, storage);
   glTexStorage2D(GL_TEXTURE_2D, 1, GL_R32UI, 1, 1);
   glBindImageTexture(0, storage, 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32UI);
   GLuint zero = 0;
   glClearTexImage(storage, 0, GL_RED_INTEGER, GL_UNSIGNED_INT, &zero);
   GLuint dynamic = glCreateProgram();
   GLuint rgb;
   glGenBuffers(1, &rgb);
   glBindBuffer(GL_ARRAY_BUFFER, rgb);
   const GLubyte colors[] = {23, 45, 255, 67, 89, 255};
   glBufferData(GL_ARRAY_BUFFER, sizeof(colors), colors, GL_STATIC_DRAW);
   glVertexAttribPointer(1, 3, GL_UNSIGNED_BYTE, GL_TRUE, 0, NULL);
   glEnableVertexAttribArray(1);
   attach(dynamic, GL_VERTEX_SHADER,
          "#version 430\nlayout(location=0) in vec4 pos;\n"
          "layout(location=1) in vec3 rgb;\n"
          "flat out int tag; out vec2 coords;\n"
          "void main() { gl_Position = pos; tag = gl_VertexID; coords = pos.xy + 2 * rgb.z; }");
   attach(dynamic, GL_GEOMETRY_SHADER,
          "#version 430\nlayout(points) in; layout(points, max_vertices=2) out;\n"
          "layout(binding=0, r32ui) uniform uimage2D counter;\n"
          "flat in int tag[]; in vec2 coords[]; flat out int value;\n"
          "void main() { imageAtomicAdd(counter, ivec2(0), 1u);"
          "for (int i = 0; i < tag[0] + 1; i++) {"
          "gl_Position = gl_in[0].gl_Position; gl_Layer = i;"
          "value = int(coords[0].x) + 10 * tag[0] + gl_PrimitiveIDIn + i;"
          "EmitVertex(); EndPrimitive(); } }");
   attach(dynamic, GL_FRAGMENT_SHADER,
          "#version 430\nflat in int value; out int color;\n"
          "void main() { color = value; }");
   glTransformFeedbackVaryings(dynamic, 1, &varying, GL_INTERLEAVED_ATTRIBS);
   glLinkProgram(dynamic);
   glGetProgramiv(dynamic, GL_LINK_STATUS, &linked);
   assert(linked);
   glUseProgram(dynamic);
   GLuint index, indirect;
   glGenBuffers(1, &index);
   glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, index);
   const GLushort order[] = {99, 1, 65535, 0};
   glEnable(GL_PRIMITIVE_RESTART_FIXED_INDEX);
   glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof(order), order, GL_STATIC_DRAW);
   glGenBuffers(1, &indirect);
   glBindBuffer(GL_DRAW_INDIRECT_BUFFER, indirect);
   const GLuint command[] = {3, 1, 1, 0, 0, 1, 1, 1, 0, 0};
   glBufferData(GL_DRAW_INDIRECT_BUFFER, sizeof(command), command, GL_STATIC_DRAW);
   GLuint parameter;
   glGenBuffers(1, &parameter);
   glBindBuffer(GL_PARAMETER_BUFFER, parameter);
   const GLuint requested = 2;
   PFNGLMULTIDRAWELEMENTSINDIRECTCOUNTPROC draw_count =
      (PFNGLMULTIDRAWELEMENTSINDIRECTCOUNTPROC)eglGetProcAddress("glMultiDrawElementsIndirectCount");
   assert(draw_count);
   glBufferData(GL_PARAMETER_BUFFER, sizeof(requested), &requested, GL_STATIC_DRAW);
   for (unsigned i = 0; i < 3; i++) {
      GLuint stats[3];
      GLenum targets[] = {GL_VERTICES_SUBMITTED_ARB, GL_GEOMETRY_SHADER_INVOCATIONS,
                          GL_GEOMETRY_SHADER_PRIMITIVES_EMITTED_ARB};
      glGenQueries(3, stats);
      for (unsigned j = 0; j < 3; j++)
         glBeginQuery(targets[j], stats[j]);
      glBeginTransformFeedback(GL_POINTS);
      if (i == 2)
         draw_count(GL_POINTS, GL_UNSIGNED_SHORT, NULL, 0, 1, 20);
      else if (i)
         glDrawElementsIndirect(GL_POINTS, GL_UNSIGNED_SHORT, NULL);
      else
         glDrawElements(GL_POINTS, 3, GL_UNSIGNED_SHORT, (void *)sizeof(GLushort));
      glEndTransformFeedback();
      for (unsigned j = 0; j < 3; j++) {
         GLuint result;
         glEndQuery(targets[j]);
         glGetQueryObjectuiv(stats[j], GL_QUERY_RESULT, &result);
         assert(result == (j == 2 ? 3 : 2));
      }
      glDeleteQueries(3, stats);
      int captured[3];
      glGetBufferSubData(GL_TRANSFORM_FEEDBACK_BUFFER, 0, sizeof(captured), captured);
      glGetTexImage(GL_TEXTURE_2D_ARRAY, 0, GL_RED_INTEGER, GL_INT, layers);
      assert(glGetError() == GL_NO_ERROR);
      printf("indirect %u values %d %d %d layers %d %d\n",
             i, captured[0], captured[1], captured[2], layers[0], layers[1]);
      assert(captured[0] == 12 && captured[1] == 13 && captured[2] == 3);
      assert(layers[0] == 3 && layers[1] == 13);
   }
   GLuint condition, total;
   glGenQueries(1, &condition);
   glBeginQuery(GL_ANY_SAMPLES_PASSED, condition);
   glEndQuery(GL_ANY_SAMPLES_PASSED);
   glBeginConditionalRender(condition, GL_QUERY_WAIT);
   glDrawArrays(GL_POINTS, 0, 2);
   glEndConditionalRender();
   glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT);
   glGetTexImage(GL_TEXTURE_2D, 0, GL_RED_INTEGER, GL_UNSIGNED_INT, &total);
   assert(total == 6);
   glBeginConditionalRender(condition, GL_QUERY_WAIT_INVERTED);
   glDrawTransformFeedback(GL_POINTS, feedback);
   glEndConditionalRender();
   glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT);
   glGetTexImage(GL_TEXTURE_2D, 0, GL_RED_INTEGER, GL_UNSIGNED_INT, &total);
   assert(glGetError() == GL_NO_ERROR);
   assert(total == 8);
   PFNGLGETTEXTUREHANDLEARBPROC get_handle =
      (PFNGLGETTEXTUREHANDLEARBPROC)eglGetProcAddress("glGetTextureHandleARB");
   PFNGLMAKETEXTUREHANDLERESIDENTARBPROC make_resident =
      (PFNGLMAKETEXTUREHANDLERESIDENTARBPROC)eglGetProcAddress("glMakeTextureHandleResidentARB");
   PFNGLUNIFORMHANDLEUI64ARBPROC set_handle =
      (PFNGLUNIFORMHANDLEUI64ARBPROC)eglGetProcAddress("glUniformHandleui64ARB");
   check_extension("GL_ARB_bindless_texture");
   GLuint bindless = glCreateProgram();
   attach(bindless, GL_VERTEX_SHADER, "#version 430\nvoid main(){ gl_Position=vec4(0,0,0,1); }");
   attach(bindless, GL_GEOMETRY_SHADER,
          "#version 430\n#extension GL_ARB_bindless_texture:require\n"
          "layout(points) in; layout(points,max_vertices=1) out;"
          "layout(bindless_sampler) uniform usampler2D source; flat out int value;"
          "void main(){ gl_Position=gl_in[0].gl_Position; gl_Layer=0;"
          "value=int(texelFetch(source, ivec2(0), 0).r); EmitVertex(); }");
   attach(bindless, GL_FRAGMENT_SHADER,
          "#version 430\nflat in int value; out int color; void main(){ color=value; }");
   glLinkProgram(bindless);
   glGetProgramiv(bindless, GL_LINK_STATUS, &linked);
   assert(linked);
   glUseProgram(bindless);
   glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
   glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
   GLuint64 handle = get_handle(storage);
   make_resident(handle);
   set_handle(glGetUniformLocation(bindless, "source"), handle);
   glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);
   glDrawArrays(GL_POINTS, 0, 1);
   glGetTexImage(GL_TEXTURE_2D_ARRAY, 0, GL_RED_INTEGER, GL_INT, layers);
   assert(glGetError() == GL_NO_ERROR);
   assert(layers[0] == 8);
   eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
   eglDestroyContext(dpy, ctx);
   assert(eglBindAPI(EGL_OPENGL_ES_API));
   const EGLint attribs[] = { EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE };
   ctx = eglCreateContext(dpy, EGL_NO_CONFIG_KHR, EGL_NO_CONTEXT, attribs);
   assert(eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx));
   check_extension("GL_EXT_geometry_shader");
   check_extension("GL_EXT_tessellation_shader");
   check_extension("GL_OES_geometry_shader");
   check_extension("GL_OES_tessellation_shader");
   check_extension("GL_OES_viewport_array");
   eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
   eglDestroyContext(dpy, ctx);
   eglTerminate(dpy);
   return 0;
}
