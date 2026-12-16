const content = {
  "actionExecutions": [
    {
      "id": "fruit",
      "title": "Color & Quantity",
      "scene": "assets/media/instructions/robolab-actions/fruit/shared-start.jpg",
      "note": "",
      "examples": [
        {
          "instruction": "Put all the green fruit on the plate",
          "highlights": [
            {
              "text": "green fruit",
              "color": "green"
            }
          ],
          "fullRollout": "assets/media/instructions/robolab-actions/fruit/t040-ep03.mp4"
        },
        {
          "instruction": "Put all the oranges on the plate",
          "highlights": [
            {
              "text": "oranges",
              "color": "orange"
            }
          ],
          "fullRollout": "assets/media/instructions/robolab-actions/fruit/t047-ep03.mp4"
        },
        {
          "instruction": "Put three fruits on the plate",
          "highlights": [
            {
              "text": "three fruits"
            }
          ],
          "fullRollout": "assets/media/instructions/robolab-actions/fruit/t043-ep03.mp4"
        }
      ]
    },
    {
      "id": "stacking",
      "title": "Stacking Constraints",
      "scene": "assets/media/instructions/robolab-actions/stacking/shared-start.jpg",
      "note": "",
      "examples": [
        {
          "instruction": "Stack the blocks into a tower",
          "highlights": [
            {
              "text": "into a tower"
            }
          ],
          "fullRollout": "assets/media/instructions/robolab-actions/stacking/t013-ep08.mp4"
        },
        {
          "instruction": "Stack the blocks in the order from bottom to top: red, blue, green, yellow",
          "highlights": [
            {
              "text": "from bottom to top:"
            },
            {
              "text": "red",
              "color": "red"
            },
            {
              "text": "blue",
              "color": "blue"
            },
            {
              "text": "green",
              "color": "green"
            },
            {
              "text": "yellow",
              "color": "yellow"
            }
          ],
          "fullRollout": "assets/media/instructions/robolab-actions/stacking/t014-ep07.mp4"
        }
      ]
    },
    {
      "id": "objects",
      "title": "Object Selection",
      "scene": "assets/media/instructions/robolab-actions/objects/shared-start.jpg",
      "note": "",
      "examples": [
        {
          "instruction": "Put the lizards in the bin",
          "highlights": [
            {
              "text": "lizards"
            }
          ],
          "fullRollout": "assets/media/instructions/robolab-actions/objects/t000-ep07.mp4"
        },
        {
          "instruction": "Sort all rubiks cubes into the bin",
          "highlights": [
            {
              "text": "rubiks cubes"
            }
          ],
          "fullRollout": "assets/media/instructions/robolab-actions/objects/t092-ep03.mp4"
        }
      ]
    },
    {
      "id": "goals",
      "title": "Goals & Actions",
      "scene": "assets/media/instructions/robolab-actions/goals/shared-start.jpg",
      "note": "",
      "examples": [
        {
          "instruction": "Put the whiteboard marker in the mug",
          "highlights": [
            {
              "text": "whiteboard marker"
            },
            {
              "text": "in the mug"
            }
          ],
          "fullRollout": "assets/media/instructions/robolab-actions/goals/t055-ep07.mp4"
        },
        {
          "instruction": "Pick up the eye glasses",
          "highlights": [
            {
              "text": "eye glasses"
            }
          ],
          "fullRollout": "assets/media/instructions/robolab-actions/goals/t066-ep09.mp4"
        }
      ]
    },
    {
      "id": "spatial",
      "title": "Spatial Relations",
      "scene": "assets/media/instructions/robolab-actions/spatial/shared-start.jpg",
      "note": "",
      "examples": [
        {
          "instruction": "Put the rubiks cube behind the bowl",
          "highlights": [
            {
              "text": "behind"
            }
          ],
          "fullRollout": "assets/media/instructions/robolab-actions/spatial/t085-ep04.mp4"
        },
        {
          "instruction": "Put the rubiks cube to the left of the bowl",
          "highlights": [
            {
              "text": "to the left of"
            }
          ],
          "fullRollout": "assets/media/instructions/robolab-actions/spatial/t087-ep01.mp4"
        }
      ]
    }
  ],
  "reportUrl": "https://arxiv.org/pdf/2612.24933",
  "videoQuality": {
    "default": "720p",
    "options": [
      {
        "id": "1080p",
        "label": "1080p Full HD"
      },
      {
        "id": "720p",
        "label": "720p HD",
        "note": "Default web quality"
      },
      {
        "id": "480p",
        "label": "480p SD",
        "note": "Data saver"
      }
    ]
  },
  "opening": {
    "video": "assets/media/release/s01-opening-web-1080p.mp4",
    "mobileVideo": "assets/media/release/s01-opening-web-720p.mp4",
    "poster": "assets/media/release/s01-opening-release-hold.jpg"
  },
  "release": {
    "video": "assets/media/release/hwm0-overview-bgm-720p.mp4?v=3d58024a2b",
    "sources": {
      "1080p": "assets/media/release/hwm0-overview-bgm-1080p.mp4?v=759c17cd11",
      "720p": "assets/media/release/hwm0-overview-bgm-720p.mp4?v=3d58024a2b",
      "480p": "assets/media/release/hwm0-overview-bgm-480p.mp4?v=7b6782d183"
    },
    "poster": "assets/media/release/hwm0-release-v2.jpg?v=6888790a92",
    "label": "HWM-0 overview film: unified world modeling, eight benchmarks, instruction following, and real-robot execution"
  },
  "architecture": {
    "image": "assets/media/overview/model-architecture.png",
    "width": 3023,
    "height": 1412,
    "alt": "A vision-language model encodes the image and instruction. A video transformer predicts future frames, and an action transformer reads video features to predict motion. Two insets show token visibility and the time alignment of video and actions.",
    "caption": "HWM-0 architecture. The vision-language model conditions both experts through cross-attention. At selected layers, action queries read video keys and values; the video expert does not read action tokens. The insets in Figure 2 of the report illustrate this dependency and how video positions align with the action sampling clock.",
    "interactive": {
      "stages": {
        "s1": {
          "label": "Stage 1 · VLM SFT",
          "vlmBadge": "Trainable · Cross-Entropy",
          "videoBadge": "Not Trained in Stage 1",
          "actionBadge": "Not Trained in Stage 1",
          "summary": "Stage 1 applies supervised fine-tuning (SFT) to the understanding branch on embodied recognition, spatial grounding, subtask prediction, and process prediction."
        },
        "s2": {
          "label": "Stage 2 · Video Pretrain",
          "vlmBadge": "Semantic Conditioner",
          "videoBadge": "Trainable · ~100k hrs Video",
          "actionBadge": "Action-Free Pretraining",
          "summary": "Stage 2 pretrains the Video DiT on approximately 100,000 hours of human, robot, and simulated interaction video via flow matching, requiring no action annotations."
        },
        "s3": {
          "label": "Stage 3 · Joint World-Action",
          "vlmBadge": "Frozen Conditioner",
          "videoBadge": "Joint Flow Matching",
          "actionBadge": "Joint Flow Matching",
          "summary": "The VLM conditions both DiT experts. At selected layers, Action queries attend to Current and noisy Future video KV without waiting for RGB decoding, while Video does not attend to Action tokens."
        }
      },
      "maskRows": [
        {
          "id": "instr",
          "label": "Instr.",
          "branch": "vlm",
          "mask": [
            1,
            0,
            0,
            0,
            0
          ],
          "summary": "Instruction (VLM): Attends only within the understanding branch and never depends on future video latents or robot actions."
        },
        {
          "id": "history",
          "label": "History",
          "branch": "video",
          "mask": [
            1,
            1,
            1,
            0,
            0
          ],
          "summary": "History: Packed historical video tokens attend to VLM context and observed visual frames, with no visibility into Action tokens."
        },
        {
          "id": "current",
          "label": "Current",
          "branch": "video",
          "mask": [
            1,
            1,
            1,
            1,
            0
          ],
          "summary": "Current: Participates in Video DiT attention alongside VLM context, History, and Future video tokens, and does not attend to Action tokens."
        },
        {
          "id": "future",
          "label": "Future",
          "branch": "video",
          "mask": [
            1,
            1,
            1,
            1,
            0
          ],
          "summary": "Future: Denoises future observations from VLM context, History, and Current tokens. Because Video does not attend to Action tokens, video pretraining requires no action labels."
        },
        {
          "id": "action",
          "label": "Action",
          "branch": "action",
          "mask": [
            1,
            0,
            1,
            1,
            1
          ],
          "summary": "Action: At selected layers, Action queries attend to VLM context plus Current and noisy Future video KV without waiting for RGB decoding, alongside Action self-attention."
        }
      ],
      "rope": [
        {
          "id": 0,
          "label": "Now",
          "videoLabel": "Current",
          "actionSteps": [
            0
          ],
          "summary": "Video self-attention uses spatiotemporal 3D RoPE, while current video features anchor the start of the 1D action timeline."
        },
        {
          "id": 1,
          "label": "Near",
          "videoLabel": "Near Future",
          "actionSteps": [
            1,
            2,
            3
          ],
          "summary": "During joint denoising, action tokens attend to near-future video features aligned along the shared 1D timeline."
        },
        {
          "id": 2,
          "label": "Horizon",
          "videoLabel": "Future Horizon",
          "actionSteps": [
            4,
            5,
            6
          ],
          "summary": "Predicted future frames and the action trajectory advance together on the same physical timeline."
        }
      ]
    },
    "dynamicRollout": {
      "defaultEpisode": 0,
      "episodes": [
        {
          "id": "tennis",
          "shortLabel": "01 · Tennis ball",
          "sceneTitle": "Ball into bowl",
          "embodiment": "Single-Arm Gripper",
          "instruction": "Pick the tennis ball and place it into the bowl.",
          "predictionVideo": "assets/media/instructions/task-predictions/ball-into-bowl/a-prediction.mp4",
          "rolloutVideo": "assets/media/instructions/task-predictions/ball-into-bowl/a-rollout.mp4",
          "horizonSec": 3.8,
          "stateInit": [
            0.24,
            0.62,
            0.78,
            0.44,
            0.31,
            0.84,
            0.56,
            0.28,
            0.69,
            0.51,
            0.18,
            0.22,
            0.86,
            0.82
          ],
          "stateEnd": [
            0.68,
            0.38,
            0.46,
            0.79,
            0.66,
            0.41,
            0.29,
            0.72,
            0.43,
            0.74,
            0.62,
            0.58,
            0.26,
            0.24
          ],
          "actionCurves": [
            [
              0.18,
              0.21,
              0.28,
              0.39,
              0.52,
              0.63,
              0.68,
              0.65,
              0.54,
              0.41,
              0.33,
              0.31,
              0.35,
              0.46,
              0.58,
              0.64,
              0.66,
              0.65
            ],
            [
              0.76,
              0.74,
              0.68,
              0.57,
              0.44,
              0.32,
              0.25,
              0.26,
              0.35,
              0.49,
              0.64,
              0.75,
              0.81,
              0.79,
              0.68,
              0.56,
              0.49,
              0.47
            ],
            [
              0.62,
              0.58,
              0.49,
              0.36,
              0.24,
              0.18,
              0.22,
              0.38,
              0.59,
              0.76,
              0.84,
              0.82,
              0.69,
              0.51,
              0.38,
              0.34,
              0.36,
              0.38
            ],
            [
              0.44,
              0.46,
              0.51,
              0.58,
              0.64,
              0.67,
              0.65,
              0.59,
              0.52,
              0.46,
              0.42,
              0.41,
              0.44,
              0.49,
              0.53,
              0.55,
              0.54,
              0.54
            ],
            [
              0.88,
              0.88,
              0.87,
              0.85,
              0.78,
              0.42,
              0.16,
              0.14,
              0.14,
              0.15,
              0.16,
              0.18,
              0.48,
              0.82,
              0.88,
              0.89,
              0.89,
              0.89
            ]
          ],
          "grounding": [
            320,
            180,
            [
              136.02,
              125.25,
              152.88,
              143.25
            ]
          ],
          "subtaskPrompt": "Q: What is the current subtask?",
          "subtaskAnswer": "A: Grasp the tennis ball and place it into the bowl.",
          "historyPrevPoster": "assets/media/overview/model/ep-tennis-hist0.jpg",
          "historyPoster": "assets/media/overview/model/ep-tennis-hist1.jpg",
          "currentPoster": "assets/media/overview/model/ep-tennis-cur.jpg",
          "startSec": 1.2
        },
        {
          "id": "soccer",
          "shortLabel": "02 · Soccer ball",
          "sceneTitle": "Ball into bowl",
          "embodiment": "Single-Arm Gripper",
          "instruction": "Pick the mini soccer ball and place it into the bowl.",
          "predictionVideo": "assets/media/instructions/task-predictions/ball-into-bowl/b-prediction.mp4",
          "rolloutVideo": "assets/media/instructions/task-predictions/ball-into-bowl/b-rollout.mp4",
          "horizonSec": 3.1,
          "stateInit": [
            0.24,
            0.62,
            0.78,
            0.44,
            0.31,
            0.84,
            0.56,
            0.28,
            0.69,
            0.51,
            0.18,
            0.22,
            0.86,
            0.82
          ],
          "stateEnd": [
            0.74,
            0.49,
            0.35,
            0.82,
            0.58,
            0.33,
            0.41,
            0.66,
            0.36,
            0.78,
            0.55,
            0.61,
            0.28,
            0.25
          ],
          "actionCurves": [
            [
              0.18,
              0.26,
              0.38,
              0.54,
              0.69,
              0.78,
              0.81,
              0.76,
              0.64,
              0.49,
              0.38,
              0.34,
              0.37,
              0.45,
              0.54,
              0.61,
              0.63,
              0.63
            ],
            [
              0.76,
              0.71,
              0.61,
              0.48,
              0.36,
              0.29,
              0.28,
              0.34,
              0.46,
              0.61,
              0.73,
              0.8,
              0.82,
              0.76,
              0.65,
              0.55,
              0.5,
              0.49
            ],
            [
              0.62,
              0.55,
              0.44,
              0.31,
              0.21,
              0.17,
              0.24,
              0.42,
              0.63,
              0.79,
              0.86,
              0.83,
              0.68,
              0.49,
              0.36,
              0.33,
              0.35,
              0.37
            ],
            [
              0.44,
              0.42,
              0.38,
              0.34,
              0.32,
              0.35,
              0.42,
              0.51,
              0.6,
              0.66,
              0.68,
              0.65,
              0.59,
              0.53,
              0.49,
              0.47,
              0.47,
              0.47
            ],
            [
              0.88,
              0.88,
              0.86,
              0.82,
              0.68,
              0.32,
              0.15,
              0.14,
              0.14,
              0.15,
              0.17,
              0.24,
              0.58,
              0.84,
              0.88,
              0.89,
              0.89,
              0.89
            ]
          ],
          "grounding": [
            320,
            180,
            [
              160,
              104,
              180,
              123
            ]
          ],
          "subtaskPrompt": "Q: What is the current subtask?",
          "subtaskAnswer": "A: Grasp the mini soccer ball and place it into the bowl.",
          "historyPrevPoster": "assets/media/overview/model/ep-soccer-hist1.jpg",
          "historyPoster": "assets/media/overview/model/ep-soccer-hist0.jpg",
          "currentPoster": "assets/media/overview/model/ep-soccer-cur.jpg",
          "startSec": 1.2
        },
        {
          "id": "banana",
          "shortLabel": "03 · Banana",
          "sceneTitle": "Fruit into bucket",
          "embodiment": "Single-Arm Gripper",
          "instruction": "Pick the banana and place it into the bucket.",
          "predictionVideo": "assets/media/instructions/task-predictions/fruit-into-bucket/b-prediction.mp4",
          "rolloutVideo": "assets/media/instructions/task-predictions/fruit-into-bucket/b-rollout.mp4",
          "horizonSec": 4.5,
          "stateInit": [
            0.31,
            0.58,
            0.72,
            0.49,
            0.37,
            0.79,
            0.61,
            0.33,
            0.64,
            0.46,
            0.22,
            0.27,
            0.88,
            0.85
          ],
          "stateEnd": [
            0.59,
            0.31,
            0.62,
            0.76,
            0.71,
            0.44,
            0.27,
            0.79,
            0.48,
            0.69,
            0.64,
            0.52,
            0.22,
            0.21
          ],
          "actionCurves": [
            [
              0.22,
              0.29,
              0.41,
              0.56,
              0.68,
              0.74,
              0.72,
              0.63,
              0.48,
              0.34,
              0.25,
              0.23,
              0.28,
              0.38,
              0.48,
              0.55,
              0.58,
              0.58
            ],
            [
              0.72,
              0.65,
              0.53,
              0.39,
              0.28,
              0.22,
              0.24,
              0.35,
              0.51,
              0.68,
              0.8,
              0.86,
              0.84,
              0.75,
              0.63,
              0.54,
              0.5,
              0.49
            ],
            [
              0.64,
              0.57,
              0.46,
              0.33,
              0.22,
              0.16,
              0.21,
              0.39,
              0.62,
              0.79,
              0.88,
              0.86,
              0.72,
              0.53,
              0.39,
              0.34,
              0.35,
              0.36
            ],
            [
              0.48,
              0.52,
              0.59,
              0.67,
              0.72,
              0.73,
              0.69,
              0.61,
              0.51,
              0.43,
              0.39,
              0.4,
              0.45,
              0.51,
              0.55,
              0.57,
              0.57,
              0.57
            ],
            [
              0.89,
              0.89,
              0.87,
              0.83,
              0.69,
              0.34,
              0.16,
              0.14,
              0.14,
              0.15,
              0.16,
              0.21,
              0.54,
              0.83,
              0.89,
              0.9,
              0.9,
              0.9
            ]
          ],
          "grounding": [
            320,
            180,
            [
              164,
              75,
              180,
              105
            ]
          ],
          "subtaskPrompt": "Q: What is the current subtask?",
          "subtaskAnswer": "A: Grasp the banana and place it into the bucket.",
          "historyPrevPoster": "assets/media/overview/model/ep-banana-hist1.jpg",
          "historyPoster": "assets/media/overview/model/ep-banana-hist0.jpg",
          "currentPoster": "assets/media/overview/model/ep-banana-cur.jpg",
          "startSec": 1.2
        }
      ]
    }
  },
  "featureFilms": {
    "ego-data-film": {
      "video": "assets/media/data/human/ego-vqa.mp4?v=3bbe8fea01",
      "poster": "assets/media/data/human/ego-vqa.jpg?v=872adad045",
      "label": "Hand tracking and visual questions in a first-person shirt-hanging demonstration, followed by a montage of human activities",
      "sources": {
        "720p": "assets/media/data/human/ego-vqa.mp4?v=3bbe8fea01",
        "480p": "assets/media/data/human/ego-vqa-480p.mp4?v=be020074e4"
      }
    },
    "unified-model-film": {
      "video": "assets/media/overview/unified-model.mp4?v=35e48fb268",
      "poster": "assets/media/overview/unified-model.jpg?v=ad1fe4cfa4",
      "label": "Human, simulated, and real-robot clothing tasks shown as embodied understanding, world prediction, and action generation",
      "sources": {
        "720p": "assets/media/overview/unified-model.mp4?v=35e48fb268",
        "480p": "assets/media/overview/unified-model-480p.mp4?v=8858b26b14"
      }
    }
  },
  "instructions": [
    {
      "id": "agilex-bowls",
      "title": "AgileX · Bowls",
      "note": "Starting from the same tabletop view, HWM-0 redirects motion across three bowls and switches the acting arm.",
      "variants": [
        {
          "instruction": "Use your left hand to pick up the pink bowl at the back left.",
          "targetColor": "pink",
          "video": "assets/media/instructions/agilex-bowls/c.mp4",
          "grounding": [
            320,
            270,
            5,
            [
              46,
              36,
              91,
              75
            ]
          ]
        },
        {
          "instruction": "Use your right hand to pick up the green bowl.",
          "targetColor": "green",
          "video": "assets/media/instructions/agilex-bowls/a.mp4",
          "grounding": [
            320,
            270,
            5,
            [
              236,
              86,
              300,
              137
            ]
          ]
        },
        {
          "instruction": "Use your right hand to pick up the white bowl.",
          "targetColor": "white",
          "video": "assets/media/instructions/agilex-bowls/b.mp4",
          "grounding": [
            320,
            270,
            5,
            [
              222,
              38,
              270,
              79
            ]
          ]
        }
      ]
    },
    {
      "id": "agilex-basket",
      "title": "AgileX · Place in basket",
      "note": "Each generated future places a different instructed object into the shared basket.",
      "variants": [
        {
          "instruction": "Use your right hand to pick up the white plastic cup.",
          "targetColor": "white",
          "video": "assets/media/instructions/agilex-basket/a.mp4",
          "grounding": [
            320,
            270,
            10,
            [
              261,
              108,
              303,
              156
            ]
          ]
        },
        {
          "instruction": "Use your right hand to pick up the round green fruit.",
          "targetColor": "green",
          "video": "assets/media/instructions/agilex-basket/c.mp4",
          "grounding": [
            320,
            270,
            10,
            [
              217,
              119,
              252,
              163
            ]
          ]
        },
        {
          "instruction": "Use your left hand to pick up the blue cup.",
          "targetColor": "blue",
          "video": "assets/media/instructions/agilex-basket/b.mp4",
          "grounding": [
            320,
            270,
            10,
            [
              116,
              86,
              140,
              117
            ]
          ]
        }
      ]
    },
    {
      "id": "agilex-0399",
      "title": "AgileX · Pick up",
      "note": "From the same starting observation, the instructions change which object to pick up and which arm to use.",
      "variants": [
        {
          "instruction": "Use your right hand to pick up the black L-shaped piece.",
          "targetColor": "black",
          "video": "assets/media/instructions/agilex-0399/a.mp4",
          "grounding": [
            320,
            270,
            10,
            [
              218,
              133,
              250,
              178
            ]
          ]
        },
        {
          "instruction": "Use your right hand to pick up the long yellow piece.",
          "targetColor": "yellow",
          "video": "assets/media/instructions/agilex-0399/c.mp4",
          "grounding": [
            320,
            270,
            10,
            [
              160,
              134,
              182,
              172
            ]
          ]
        },
        {
          "instruction": "Use your left hand to pick up the small green cube.",
          "targetColor": "green",
          "video": "assets/media/instructions/agilex-0399/b.mp4",
          "grounding": [
            320,
            270,
            10,
            [
              106,
              133,
              125,
              155
            ]
          ]
        }
      ]
    },
    {
      "id": "wuji-objects",
      "title": "Wuji · Pick up",
      "note": "Three generated pick-up futures conditioned on the same initial Wuji observation, produced by a separately fine-tuned HWM-0 variant.",
      "variants": [
        {
          "instruction": "Use your left hand to pick up the red rectangular block.",
          "targetColor": "red",
          "video": "assets/media/instructions/wuji-objects/b.mp4",
          "grounding": [
            320,
            180,
            10,
            [
              71,
              115,
              95,
              131
            ]
          ]
        },
        {
          "instruction": "Use your right hand to pick up the orange fruit-shaped object.",
          "targetColor": "orange",
          "video": "assets/media/instructions/wuji-objects/c.mp4",
          "grounding": [
            320,
            180,
            10,
            [
              217,
              119,
              239,
              141
            ]
          ]
        },
        {
          "instruction": "Use your right hand to pick up the green block.",
          "targetColor": "green",
          "video": "assets/media/instructions/wuji-objects/a.mp4",
          "grounding": [
            320,
            180,
            10,
            [
              211,
              95,
              229,
              113
            ]
          ]
        }
      ]
    },
    {
      "id": "wuji-3567078",
      "title": "Wuji · Pick up (left/right)",
      "note": "Three instructions direct the hands toward different objects from the same starting observation.",
      "variants": [
        {
          "instruction": "Use your left hand to pick up the red rectangular block.",
          "targetColor": "red",
          "video": "assets/media/instructions/wuji-3567078/a.mp4",
          "grounding": [
            320,
            180,
            10,
            [
              101,
              83,
              123,
              99
            ]
          ]
        },
        {
          "instruction": "Use your left hand to pick up the orange fruit-shaped object.",
          "targetColor": "orange",
          "video": "assets/media/instructions/wuji-3567078/b.mp4",
          "grounding": [
            320,
            180,
            10,
            [
              73,
              139,
              97,
              163
            ]
          ]
        },
        {
          "instruction": "Use your right hand to pick up the blue can.",
          "targetColor": "blue",
          "video": "assets/media/instructions/wuji-3567078/c.mp4",
          "grounding": [
            320,
            180,
            10,
            [
              192,
              74,
              206,
              94
            ]
          ]
        }
      ]
    },
    {
      "id": "robodojo-pieces",
      "title": "RoboDojo · Letters",
      "note": "Predicted arm trajectories shift between the red B, yellow D and blue R under edited instructions.",
      "variants": [
        {
          "instruction": "Use your left hand to pick up the red letter B.",
          "targetColor": "red",
          "video": "assets/media/instructions/robodojo-pieces/b.mp4",
          "grounding": [
            320,
            360,
            5,
            [
              153,
              131,
              165,
              147
            ]
          ]
        },
        {
          "instruction": "Use your right hand to pick up the yellow letter D.",
          "targetColor": "yellow",
          "video": "assets/media/instructions/robodojo-pieces/c.mp4",
          "grounding": [
            320,
            360,
            5,
            [
              233,
              125,
              242,
              140
            ]
          ]
        },
        {
          "instruction": "Use your left hand to pick up the blue letter R.",
          "targetColor": "blue",
          "video": "assets/media/instructions/robodojo-pieces/a.mp4",
          "grounding": [
            320,
            360,
            5,
            [
              131,
              128,
              144,
              142
            ]
          ]
        }
      ]
    }
  ],
  "taskPredictions": [
    {
      "id": "sort-into-baskets",
      "title": "Sort into baskets",
      "sceneAlt": "Starting scene shown from the main camera",
      "examples": [
        {
          "instruction": "Place watch objects into the left white basket until that category is finished.",
          "predictionSequence": "assets/media/instructions/task-predictions/sort-into-baskets/a-prediction-main.mp4",
          "fullRollout": "assets/media/instructions/task-predictions/sort-into-baskets/a-rollout.mp4",
          "predictionGrounding": [
            320,
            240,
            30,
            [
              94,
              130,
              109,
              143
            ]
          ],
          "rolloutGrounding": [
            640,
            480,
            30,
            [
              189,
              261,
              220,
              289
            ]
          ]
        },
        {
          "instruction": "Place Labubu objects into the right red basket, then return to origin.",
          "predictionSequence": "assets/media/instructions/task-predictions/sort-into-baskets/b-prediction-main.mp4",
          "fullRollout": "assets/media/instructions/task-predictions/sort-into-baskets/b-rollout.mp4",
          "predictionGrounding": [
            320,
            240,
            30,
            [
              212,
              123,
              237,
              149
            ]
          ],
          "rolloutGrounding": [
            640,
            480,
            30,
            [
              421,
              245,
              474,
              298
            ]
          ]
        },
        {
          "instruction": "Place pen objects into the middle blue basket until that category is finished.",
          "predictionSequence": "assets/media/instructions/task-predictions/sort-into-baskets/c-prediction-main.mp4",
          "fullRollout": "assets/media/instructions/task-predictions/sort-into-baskets/c-rollout.mp4",
          "predictionGrounding": [
            320,
            240,
            30,
            [
              127,
              135,
              160,
              159
            ]
          ],
          "rolloutGrounding": [
            640,
            480,
            30,
            [
              258,
              277,
              322,
              316
            ]
          ]
        }
      ],
      "mainViewHeight": 240
    },
    {
      "id": "fasten-screws",
      "title": "Fasten screws",
      "examples": [
        {
          "instruction": "Pick up the pink nut with the right arm.",
          "predictionSequence": "assets/media/instructions/task-predictions/fasten-screws/a-prediction.mp4",
          "fullRollout": "assets/media/instructions/task-predictions/fasten-screws/a-rollout.mp4",
          "predictionGrounding": [
            320,
            240,
            25,
            [
              225.5,
              113.5,
              237.5,
              123
            ]
          ],
          "rolloutGrounding": [
            640,
            480,
            30,
            [
              451,
              227,
              475,
              246
            ]
          ]
        },
        {
          "instruction": "Pick up the yellow nut with the right arm.",
          "predictionSequence": "assets/media/instructions/task-predictions/fasten-screws/b-prediction.mp4",
          "fullRollout": "assets/media/instructions/task-predictions/fasten-screws/b-rollout.mp4",
          "predictionGrounding": [
            320,
            240,
            25,
            [
              179,
              139,
              189,
              149
            ]
          ],
          "rolloutGrounding": [
            640,
            480,
            30,
            [
              360,
              280,
              380,
              301
            ]
          ]
        },
        {
          "instruction": "Pick up the blue nut with the left arm.",
          "predictionSequence": "assets/media/instructions/task-predictions/fasten-screws/c-prediction.mp4",
          "fullRollout": "assets/media/instructions/task-predictions/fasten-screws/c-rollout.mp4",
          "predictionGrounding": [
            320,
            240,
            25,
            [
              104,
              115,
              113,
              124
            ]
          ],
          "rolloutGrounding": [
            640,
            480,
            30,
            [
              206,
              229,
              226,
              249
            ]
          ]
        }
      ],
      "mainViewHeight": 240
    },
    {
      "id": "stack-blocks",
      "title": "Stack blocks",
      "examples": [
        {
          "instruction": "Pick up the leftmost block with the left arm.",
          "predictionSequence": "assets/media/instructions/task-predictions/stack-blocks/a-prediction.mp4",
          "fullRollout": "assets/media/instructions/task-predictions/stack-blocks/a-rollout.mp4",
          "predictionGrounding": [
            320,
            240,
            25,
            [
              101,
              120,
              112,
              129
            ]
          ],
          "rolloutGrounding": [
            640,
            480,
            30,
            [
              201,
              239,
              223,
              260
            ]
          ]
        },
        {
          "instruction": "Pick up the middle block with the right arm.",
          "predictionSequence": "assets/media/instructions/task-predictions/stack-blocks/b-prediction.mp4",
          "fullRollout": "assets/media/instructions/task-predictions/stack-blocks/b-rollout.mp4",
          "predictionGrounding": [
            320,
            240,
            25,
            [
              175,
              138,
              186,
              149
            ]
          ],
          "rolloutGrounding": [
            640,
            480,
            30,
            [
              350,
              276,
              372,
              299
            ]
          ]
        },
        {
          "instruction": "Pick up the rightmost block with the right arm.",
          "predictionSequence": "assets/media/instructions/task-predictions/stack-blocks/c-prediction.mp4",
          "fullRollout": "assets/media/instructions/task-predictions/stack-blocks/c-rollout.mp4",
          "predictionGrounding": [
            320,
            240,
            25,
            [
              224,
              109,
              237,
              120
            ]
          ],
          "rolloutGrounding": [
            640,
            480,
            30,
            [
              448,
              220,
              474,
              239
            ]
          ]
        }
      ],
      "mainViewHeight": 240
    },
    {
      "id": "fruit-into-bucket",
      "title": "Fruit into bucket",
      "examples": [
        {
          "instruction": "Pick the apple and place it into the bucket.",
          "predictionSequence": "assets/media/instructions/task-predictions/fruit-into-bucket/a-prediction.mp4",
          "fullRollout": "assets/media/instructions/task-predictions/fruit-into-bucket/a-rollout.mp4",
          "predictionGrounding": [
            320,
            180,
            30,
            [
              143,
              110,
              162,
              129
            ]
          ],
          "rolloutGrounding": [
            854,
            480,
            30,
            [
              380,
              293,
              435,
              347
            ]
          ]
        },
        {
          "instruction": "Pick the banana and place it into the bucket.",
          "predictionSequence": "assets/media/instructions/task-predictions/fruit-into-bucket/b-prediction.mp4",
          "fullRollout": "assets/media/instructions/task-predictions/fruit-into-bucket/b-rollout.mp4",
          "predictionGrounding": [
            320,
            180,
            30,
            [
              164,
              75,
              180,
              105
            ]
          ],
          "rolloutGrounding": [
            854,
            480,
            30,
            [
              441,
              203,
              483,
              285
            ]
          ]
        },
        {
          "instruction": "Pick the orange and place it into the bucket.",
          "predictionSequence": "assets/media/instructions/task-predictions/fruit-into-bucket/c-prediction.mp4",
          "fullRollout": "assets/media/instructions/task-predictions/fruit-into-bucket/c-rollout.mp4",
          "predictionGrounding": [
            320,
            180,
            30,
            [
              86,
              131,
              108,
              150
            ]
          ],
          "rolloutGrounding": [
            854,
            480,
            30,
            [
              228,
              347,
              289,
              406
            ]
          ]
        }
      ],
      "mainViewHeight": 180
    },
    {
      "id": "largest-fitting-ball",
      "title": "Largest fitting ball",
      "mainViewHeight": 180,
      "examples": [
        {
          "instruction": "Choose the largest ball that fits the large yellow cup. Place it in that cup, release both hands, and leave ball and cup stable.",
          "predictionSequence": "assets/media/instructions/task-predictions/largest-fitting-ball/a-prediction.mp4",
          "predictionGrounding": [
            320,
            180,
            30,
            [
              283.75,
              122.75,
              308.75,
              141.75
            ]
          ],
          "fullRollout": "assets/media/instructions/task-predictions/largest-fitting-ball/a-rollout.mp4",
          "rolloutGrounding": [
            854,
            480,
            30,
            [
              757.258,
              327.333,
              823.977,
              378
            ]
          ]
        },
        {
          "instruction": "Choose the largest ball that fits the medium orange cup. Place it in that cup, release both hands, and leave ball and cup stable.",
          "predictionSequence": "assets/media/instructions/task-predictions/largest-fitting-ball/b-prediction.mp4",
          "predictionGrounding": [
            320,
            180,
            30,
            [
              5.75,
              129.75,
              27.75,
              145.75
            ]
          ],
          "fullRollout": "assets/media/instructions/task-predictions/largest-fitting-ball/b-rollout.mp4",
          "rolloutGrounding": [
            854,
            480,
            30,
            [
              15.345,
              346,
              74.058,
              388.667
            ]
          ]
        },
        {
          "instruction": "Choose the largest ball that fits the small green cup. Place it in that cup, release both hands, and leave ball and cup stable.",
          "predictionSequence": "assets/media/instructions/task-predictions/largest-fitting-ball/c-prediction.mp4",
          "predictionGrounding": [
            320,
            180,
            30,
            [
              207.75,
              131.75,
              219.75,
              142.75
            ]
          ],
          "fullRollout": "assets/media/instructions/task-predictions/largest-fitting-ball/c-rollout.mp4",
          "rolloutGrounding": [
            854,
            480,
            30,
            [
              554.433,
              351.333,
              586.458,
              380.667
            ]
          ]
        }
      ]
    }
  ],
  "benchmarkGroups": [
    {
      "name": "General manipulation",
      "description": "Execution of complex, multi-stage, and long-horizon tasks.",
      "benchmarks": "RoboDojo · Mind2Act",
      "panels": [
        {
          "name": "RoboDojo Sim",
          "metric": "Mean SR over five categories, including Open",
          "decimals": 2,
          "range": [
            0,
            50
          ],
          "ticks": [
            0,
            25,
            50
          ],
          "baselines": [
            [
              "π0.5",
              6.93
            ],
            [
              "WALL-OSS-1.0-lite",
              34.97
            ],
            [
              "GigaBrain-0.8",
              38.09
            ],
            [
              "Era0",
              38.58
            ]
          ],
          "hwm": 40.89
        },
        {
          "name": "Mind2Act World",
          "metric": "Clean split · SR pooled across trials",
          "decimals": 2,
          "range": [
            0,
            20
          ],
          "ticks": [
            0,
            10,
            20
          ],
          "baselines": [
            [
              "π0.5",
              7.56
            ],
            [
              "KinRT",
              8.09
            ],
            [
              "OpenWAM",
              8.76
            ],
            [
              "InternW0-Δ",
              9.04
            ]
          ],
          "hwm": 17.26
        }
      ]
    },
    {
      "name": "Generalization",
      "description": "Transfer across objects, environments, and novel task compositions.",
      "benchmarks": "RoboLab-120 · RoboCasa365",
      "panels": [
        {
          "name": "RoboLab-120",
          "metric": "120 tasks · training overlap unverified",
          "decimals": 1,
          "range": [
            20,
            60
          ],
          "ticks": [
            20,
            40,
            60
          ],
          "baselines": [
            [
              "π0.5",
              28
            ],
            [
              "Cosmos3-Nano",
              36.8
            ],
            [
              "Praxis-1",
              46.2
            ],
            [
              "BiMind v0.5",
              49.2
            ]
          ],
          "hwm": 52
        },
        {
          "name": "RoboCasa365",
          "metric": "50 kitchen tasks · atomic and composite pooled",
          "decimals": 1,
          "range": [
            0,
            80
          ],
          "ticks": [
            0,
            40,
            80
          ],
          "baselines": [
            [
              "π0.5",
              16.9
            ],
            [
              "Qwen-RobotManip",
              35.9
            ],
            [
              "WorldDreamer v5",
              57.5
            ],
            [
              "minionx",
              61.6
            ]
          ],
          "hwm": 64.10
        }
      ]
    },
    {
      "name": "Robustness",
      "description": "Reliable execution under variations in observations and task conditions.",
      "benchmarks": "LIBERO-Pro · LIBERO-Plus · RoboTwin 2.0",
      "panels": [
        {
          "name": "RoboTwin 2.0",
          "metric": "Mean of Clean and Random · Motubrain uses depth",
          "decimals": 2,
          "range": [
            50,
            100
          ],
          "ticks": [
            50,
            75,
            100
          ],
          "baselines": [
            [
              "π0.5",
              58.33
            ],
            [
              "Motubrain 2.0",
              87.29
            ],
            [
              "CloudRobo-WM",
              88.98
            ],
            [
              "Noe-0-Preview",
              90.87
            ]
          ],
          "hwm": 91.35
        },
        {
          "name": "LIBERO-Plus",
          "metric": "Source-reported SR across seven perturbation categories",
          "decimals": 1,
          "range": [
            75,
            100
          ],
          "ticks": [
            75,
            87.5,
            100
          ],
          "baselines": [
            [
              "Cosmos-Policy",
              82.2
            ],
            [
              "π0.5",
              84.4
            ],
            [
              "Qwen-RobotManip",
              91.4
            ],
            [
              "InternW0-Δ",
              92.8
            ]
          ],
          "hwm": 94.15
        }
      ]
    },
    {
      "name": "Dexterous manipulation",
      "description": "Fine-grained manipulation, precise contact, and coordinated hand movements.",
      "benchmarks": "DexJoCo · HandsOn · Bench2Dex",
      "panels": [
        {
          "name": "DexJoCo-10",
          "metric": "Ten tasks excluding iPad · * uses tactile input",
          "decimals": 1,
          "range": [
            30,
            80
          ],
          "ticks": [
            30,
            55,
            80
          ],
          "baselines": [
            [
              "π0.5",
              38.54
            ],
            [
              "GR00T N1.6",
              57.3
            ],
            [
              "ME-Dex-1.0*",
              67
            ],
            [
              "PointWAM",
              69
            ]
          ],
          "hwm": 77.5
        },
        {
          "name": "HandsOn Core-50",
          "metric": "Mean SR across 50 tasks at the full horizon",
          "decimals": 1,
          "range": [
            0,
            50
          ],
          "ticks": [
            0,
            25,
            50
          ],
          "baselines": [
            [
              "DM0.5",
              21.4
            ],
            [
              "π0.5",
              24.9
            ],
            [
              "FastWAM",
              26.4
            ],
            [
              "OpenWAM",
              29.1
            ]
          ],
          "hwm": 43.0
        }
      ]
    }
  ],
  "droidFigure": {
    "models": [
      {
        "id": "pi05",
        "name": "π0.5",
        "org": "Physical Intelligence"
      },
      {
        "id": "molmoact2",
        "name": "MolmoAct2",
        "org": "Ai2"
      },
      {
        "id": "groot17",
        "name": "GR00T 1.7",
        "org": "NVIDIA"
      },
      {
        "id": "cosmos3",
        "name": "Cosmos3-Edge",
        "org": "NVIDIA"
      },
      {
        "id": "hwm0",
        "name": "HWM-0",
        "org": "Horizon Robotics",
        "ours": true
      }
    ],
    "overall": {
      "ps": [
        62.75,
        63.08,
        67.39,
        62.91,
        75.75
      ],
      "sr": [
        25.0,
        26.25,
        37.5,
        36.25,
        35.0
      ]
    },
    "tasks": [
      {
        "id": "place-a2b",
        "group": "atomic",
        "category": "Atomic instruction following",
        "name": "Place A2B",
        "summary": "Pick a specified object and place it at the instructed destination.",
        "image": "assets/media/real-world/general/tasks/place-a2b.jpg",
        "ps": [
          84.9,
          88.4,
          98.3,
          100.0,
          96.6
        ],
        "sr": [
          50,
          60,
          90,
          100,
          80
        ]
      },
      {
        "id": "spatial-pick",
        "group": "atomic",
        "category": "Atomic instruction following",
        "name": "Spatial Pick",
        "summary": "Select the object matching a spatial relation on the tabletop.",
        "image": "assets/media/real-world/general/tasks/spatial-pick.jpg",
        "ps": [
          20.0,
          20.0,
          20.0,
          30.0,
          53.33
        ],
        "sr": [
          20,
          20,
          20,
          30,
          50
        ]
      },
      {
        "id": "open-drawer",
        "group": "atomic",
        "category": "Atomic instruction following · Articulated",
        "name": "Open Drawer",
        "summary": "Grasp the handle and pull open the articulated drawer.",
        "image": "assets/media/real-world/general/tasks/open-drawer.jpg",
        "ps": [
          40.0,
          25.0,
          43.0,
          38.0,
          48.0
        ],
        "sr": [
          20,
          0,
          10,
          0,
          10
        ]
      },
      {
        "id": "color-cued-stacking",
        "group": "atomic",
        "category": "Atomic instruction following",
        "name": "Color-Cued Stacking",
        "summary": "Stack the instructed colored block onto the specified base block.",
        "image": "assets/media/real-world/general/tasks/color-cued-stacking.jpg",
        "ps": [
          85.6,
          88.1,
          90.7,
          94.9,
          93.3
        ],
        "sr": [
          20,
          40,
          50,
          70,
          50
        ]
      },
      {
        "id": "dish-clearing",
        "group": "compositional",
        "category": "Compositional instruction following",
        "name": "Dish Clearing",
        "summary": "Clear both cups and the bowl into a single target bin.",
        "image": "assets/media/real-world/general/tasks/dish-clearing.jpg",
        "ps": [
          45.0,
          67.0,
          61.0,
          28.0,
          79.0
        ],
        "sr": [
          10,
          20,
          30,
          0,
          40
        ]
      },
      {
        "id": "object-sorting",
        "group": "compositional",
        "category": "Compositional instruction following",
        "name": "Object Sorting",
        "summary": "Sort red objects to the right container and the blue object to the left.",
        "image": "assets/media/real-world/general/tasks/object-sorting.jpg",
        "ps": [
          72.0,
          77.0,
          77.0,
          53.0,
          72.0
        ],
        "sr": [
          10,
          50,
          40,
          0,
          0
        ]
      },
      {
        "id": "place-and-close",
        "group": "compositional",
        "category": "Compositional instruction following · Articulated",
        "name": "Place and Close",
        "summary": "Place an object inside the open drawer and push the drawer closed.",
        "image": "assets/media/real-world/general/tasks/place-and-close.jpg",
        "ps": [
          77.0,
          70.0,
          60.0,
          67.0,
          73.0
        ],
        "sr": [
          30,
          0,
          10,
          30,
          0
        ]
      },
      {
        "id": "marker-to-mug",
        "group": "compositional",
        "category": "Basic manipulation reference",
        "name": "Marker to Mug",
        "summary": "Pick up the marker and place it upright inside the mug.",
        "image": "assets/media/real-world/general/tasks/marker-to-mug.jpg",
        "ps": [
          77.49,
          69.15,
          89.1,
          92.4,
          90.8
        ],
        "sr": [
          40,
          20,
          50,
          60,
          50
        ]
      }
    ]
  },
  "demos": {
    "dex": [
      {
        "id": "bulb-installation",
        "title": "Bulb Installation",
        "description": "Align and install light bulbs of different sizes.",
        "video": "assets/media/real-world/dex/bulb-selection-2x.mp4",
        "poster": "assets/media/real-world/dex/bulb-selection-2x.jpg",
        "sources": {
          "720p": "assets/media/real-world/dex/bulb-selection-2x.mp4",
          "480p": "assets/media/real-world/dex/bulb-selection-2x-480p.mp4"
        },
        "focus": "Precision Manipulation"
      },
      {
        "id": "ironing-folding",
        "title": "Ironing and Folding",
        "description": "Iron and fold garments through sustained contact and coordinated motion.",
        "video": "assets/media/real-world/dex/ironing-folding-3x.mp4",
        "poster": "assets/media/real-world/dex/ironing-folding-3x.jpg",
        "sources": {
          "720p": "assets/media/real-world/dex/ironing-folding-3x.mp4",
          "480p": "assets/media/real-world/dex/ironing-folding-3x-480p.mp4"
        },
        "focus": "Contact-Rich Manipulation"
      },
      {
        "id": "clothes-hanging",
        "title": "Clothes Hanging",
        "description": "Manipulate garments and hangers through coordinated bimanual actions.",
        "video": "assets/media/real-world/dex/clothes-hanging-2x.mp4",
        "poster": "assets/media/real-world/dex/clothes-hanging-2x.jpg",
        "sources": {
          "720p": "assets/media/real-world/dex/clothes-hanging-2x.mp4",
          "480p": "assets/media/real-world/dex/clothes-hanging-2x-480p.mp4"
        },
        "focus": "Bimanual Coordination"
      }
    ],
    "agent": [
      {
        "id": "tic-tac-toe",
        "title": "Tic-Tac-Toe",
        "focus": "Strategic Reasoning",
        "description": "Reason over the board state, select the next move, and place a piece in the corresponding cell.",
        "taskInstruction": "Play tic-tac-toe.",
        "video": "assets/media/real-world/agent/tic-tac-toe-v2-720p.mp4",
        "poster": "assets/media/real-world/agent/tic-tac-toe-v2.jpg",
        "sources": {
          "1080p": "assets/media/real-world/agent/tic-tac-toe-v2-1080p.mp4",
          "720p": "assets/media/real-world/agent/tic-tac-toe-v2-720p.mp4",
          "480p": "assets/media/real-world/agent/tic-tac-toe-v2-480p.mp4"
        }
      },
      {
        "id": "table-organization",
        "title": "Table Organization",
        "focus": "Rule-Guided Organization",
        "description": "Identify object categories and organize objects according to a user-defined sorting rule.",
        "taskInstruction": "Sort objects by category, placing objects of the same category into bins of the same color.",
        "video": "assets/media/real-world/agent/object-sorting-v2-720p.mp4",
        "poster": "assets/media/real-world/agent/object-sorting-v2.jpg",
        "sources": {
          "1080p": "assets/media/real-world/agent/object-sorting-v2-1080p.mp4",
          "720p": "assets/media/real-world/agent/object-sorting-v2-720p.mp4",
          "480p": "assets/media/real-world/agent/object-sorting-v2-480p.mp4"
        }
      },
      {
        "id": "waste-sorting",
        "title": "Waste sorting",
        "focus": "World knowledge",
        "description": "Identify tabletop items and sort each into its matching bin.",
        "subtask": "Pick up the identified item and place it into the matching bin.",
        "video": null
      }
    ]
  },
  "citation": "@misc{hwm0_2026,\n  title         = {HWM-0 Technical Report: Scaling Robot Learning through Unified World Modeling},\n  author        = {{Horizon Robotics World Model Team}},\n  year          = {2026},\n  eprint        = {2612.24933},\n  archivePrefix = {arXiv},\n  primaryClass  = {cs.RO},\n  url           = {https://arxiv.org/abs/2612.24933}\n}",
  "dexterousResults": {
    "overall": {
      "ps": 84.5,
      "sr": 65.0,
      "trials": 60
    },
    "tasks": [
      {
        "demoId": "ironing-folding",
        "name": "Ironing and folding",
        "standard": {
          "setting": "Test-set garments",
          "ps": 98.33,
          "sr": 90.0
        },
        "varied": {
          "setting": "Unseen garments",
          "ps": 85.0,
          "sr": 70.0
        }
      },
      {
        "demoId": "clothes-hanging",
        "name": "Clothes hanging",
        "standard": {
          "setting": "Single garment",
          "ps": 93.33,
          "sr": 80.0
        },
        "varied": {
          "setting": "Cluttered garments",
          "ps": 98.33,
          "sr": 90.0
        }
      },
      {
        "demoId": "bulb-installation",
        "name": "Bulb installation",
        "standard": {
          "setting": "Medium bulb",
          "ps": 72.0,
          "sr": 40.0
        },
        "varied": {
          "setting": "Small / large bulbs",
          "ps": 60.0,
          "sr": 20.0
        }
      }
    ]
  },
  "scaling": {
    "checkpoints": [
      "2k",
      "5k",
      "20k",
      "50k",
      "100k"
    ],
    "targetHours": [
      2000,
      5000,
      20000,
      50000,
      100000
    ],
    "egoAction": {
      "yScale": "linear",
      "title": "Action Prediction",
      "domain": "In-domain · Open-loop",
      "metric": "Normalized action MSE ↓",
      "xLabel": "Human Data Scale (hours)",
      "range": [
        0.094,
        0.1225
      ],
      "ticks": [
        0.095,
        0.1,
        0.105,
        0.11,
        0.115,
        0.12
      ],
      "fit": {
        "a": 0.161178,
        "b": -0.042536
      },
      "points": [
        {
          "checkpoint": "2k",
          "hours": 1945.63,
          "mse": 0.11732536
        },
        {
          "checkpoint": "5k",
          "hours": 5836.74,
          "mse": 0.11079948
        },
        {
          "checkpoint": "20k",
          "hours": 19453.48,
          "mse": 0.10563249
        },
        {
          "checkpoint": "50k",
          "hours": 51027.76,
          "mse": 0.10207151
        },
        {
          "checkpoint": "100k",
          "hours": 98904.64,
          "mse": 0.09877476
        }
      ]
    },
    "inDomainClosed": {
      "title": "Robot Performance",
      "domain": "In-domain · Closed-loop",
      "metric": "Success rate (%) ↑",
      "xLabel": "Human Data Scale (hours)",
      "range": [
        0,
        50
      ],
      "ticks": [
        0,
        10,
        20,
        30,
        40,
        50
      ],
      "series": [
        {
          "id": "robocasa",
          "name": "RoboCasa (Atomic)",
          "color": "#415FD5",
          "marker": "square",
          "values": [
            33.67,
            36.44,
            38.67,
            39.0,
            40.89
          ]
        },
        {
          "id": "robodojo",
          "name": "RoboDojo",
          "color": "#7154B8",
          "marker": "circle",
          "values": [
            5.45,
            9.38,
            12.73,
            14.95,
            16.48
          ]
        }
      ]
    },
    "outDomainOpen": {
      "yScale": "log",
      "title": "Action Generalization",
      "domain": "Out-of-domain · Open-loop",
      "metric": "Normalized action MSE ↓",
      "xLabel": "Human Data Scale (hours)",
      "range": [
        0.029,
        0.095
      ],
      "ticks": [
        0.03,
        0.04,
        0.05,
        0.06,
        0.08
      ],
      "meanMse": [
        0.0625,
        0.06,
        0.0553,
        0.0511,
        0.0509
      ],
      "fit": {
        "a": 0.09729,
        "b": -0.05746
      },
      "referenceTraces": "assets/media/scaling/action-generalization-traces-blue.png"
    },
    "outDomainClosed": {
      "title": "Execution Generalization",
      "domain": "Out-of-domain · Closed-loop",
      "metric": "Success rate (%) ↑",
      "xLabel": "Human Data Scale (hours)",
      "range": [
        30,
        80
      ],
      "ticks": [
        30,
        40,
        50,
        60,
        70,
        80
      ],
      "series": [
        {
          "id": "liberopro",
          "name": "LIBERO-Pro",
          "color": "#415FD5",
          "marker": "square",
          "values": [
            63.55,
            65.85,
            66.41,
            65.85,
            67.55
          ]
        },
        {
          "id": "instructmove",
          "name": "InstructMove",
          "color": "#7154B8",
          "marker": "circle",
          "values": [
            37.33,
            45.0,
            54.0,
            54.0,
            53.0
          ],
          "ps": [
            55.19,
            61.23,
            66.86,
            66.86,
            66.92
          ]
        }
      ]
    }
  },
  "embodiedUnderstanding": {
    "tasks": {
      "recognition": {
        "name": "Object & Scene Recognition"
      },
      "localization": {
        "name": "Spatial Localization"
      },
      "subtask": {
        "name": "Subtask Prediction"
      },
      "prediction": {
        "name": "Process Prediction"
      }
    },
    "order": [
      "bread",
      "checkout",
      "watercolors",
      "toy-clock",
      "buttons",
      "blue-alarm-clock",
      "canister",
      "key-slot",
      "oven-door",
      "sweep",
      "pillowcase",
      "tissue-box"
    ],
    "cases": {
      "bread": {
        "info": {
          "responsePhases": [
            {
              "start": 696,
              "source": 696
            },
            {
              "start": 718,
              "source": 718
            }
          ],
          "task": "recognition",
          "title": "The second slice",
          "dataset": "RoboDojo",
          "question": "How many slices of bread are currently inserted in the toaster slots?",
          "terms": [
            "1 slice",
            "2 slices"
          ],
          "slow": [
            716,
            720
          ]
        },
        "video": "assets/media/instructions/embodied-understanding/bread.mp4",
        "poster": "assets/media/instructions/embodied-understanding/bread.jpg",
        "fps": 25,
        "first": 696,
        "frames": [
          {
            "frame": 696,
            "answer": "1"
          },
          {
            "frame": 697,
            "answer": "1"
          },
          {
            "frame": 698,
            "answer": "1"
          },
          {
            "frame": 699,
            "answer": "1"
          },
          {
            "frame": 700,
            "answer": "1"
          },
          {
            "frame": 701,
            "answer": "1"
          },
          {
            "frame": 702,
            "answer": "1"
          },
          {
            "frame": 703,
            "answer": "1"
          },
          {
            "frame": 704,
            "answer": "1"
          },
          {
            "frame": 705,
            "answer": "1"
          },
          {
            "frame": 706,
            "answer": "1"
          },
          {
            "frame": 707,
            "answer": "1"
          },
          {
            "frame": 708,
            "answer": "1"
          },
          {
            "frame": 709,
            "answer": "1"
          },
          {
            "frame": 710,
            "answer": "1"
          },
          {
            "frame": 711,
            "answer": "1"
          },
          {
            "frame": 712,
            "answer": "1"
          },
          {
            "frame": 713,
            "answer": "1"
          },
          {
            "frame": 714,
            "answer": "1"
          },
          {
            "frame": 715,
            "answer": "1"
          },
          {
            "frame": 716,
            "answer": "1"
          },
          {
            "frame": 717,
            "answer": "1"
          },
          {
            "frame": 718,
            "answer": "2"
          },
          {
            "frame": 719,
            "answer": "2"
          },
          {
            "frame": 720,
            "answer": "2"
          },
          {
            "frame": 721,
            "answer": "2"
          },
          {
            "frame": 722,
            "answer": "2"
          },
          {
            "frame": 723,
            "answer": "2"
          },
          {
            "frame": 724,
            "answer": "2"
          },
          {
            "frame": 725,
            "answer": "2"
          },
          {
            "frame": 726,
            "answer": "2"
          },
          {
            "frame": 727,
            "answer": "2"
          },
          {
            "frame": 728,
            "answer": "2"
          },
          {
            "frame": 729,
            "answer": "2"
          },
          {
            "frame": 730,
            "answer": "2"
          },
          {
            "frame": 731,
            "answer": "2"
          },
          {
            "frame": 732,
            "answer": "2"
          },
          {
            "frame": 733,
            "answer": "2"
          },
          {
            "frame": 734,
            "answer": "2"
          },
          {
            "frame": 735,
            "answer": "2"
          },
          {
            "frame": 736,
            "answer": "2"
          },
          {
            "frame": 737,
            "answer": "2"
          },
          {
            "frame": 738,
            "answer": "2"
          },
          {
            "frame": 739,
            "answer": "2"
          },
          {
            "frame": 740,
            "answer": "2"
          },
          {
            "frame": 741,
            "answer": "2"
          },
          {
            "frame": 742,
            "answer": "2"
          },
          {
            "frame": 743,
            "answer": "2"
          },
          {
            "frame": 744,
            "answer": "2"
          },
          {
            "frame": 745,
            "answer": "2"
          }
        ]
      },
      "checkout": {
        "info": {
          "responsePhases": [
            {
              "start": 115,
              "source": 115
            }
          ],
          "task": "recognition",
          "title": "At the checkout",
          "dataset": "AgiBot",
          "question": "What type of device is the right gripper using on the packet?",
          "terms": [
            "barcode scanner"
          ]
        },
        "video": "assets/media/instructions/embodied-understanding/checkout-crop43.mp4",
        "poster": "assets/media/instructions/embodied-understanding/checkout-crop43.jpg",
        "fps": 10,
        "first": 115,
        "frames": [
          {
            "frame": 115,
            "answer": "handheld barcode scanner"
          },
          {
            "frame": 116,
            "answer": "handheld barcode scanner"
          },
          {
            "frame": 117,
            "answer": "handheld barcode scanner"
          },
          {
            "frame": 118,
            "answer": "handheld barcode scanner"
          },
          {
            "frame": 119,
            "answer": "handheld barcode scanner"
          },
          {
            "frame": 120,
            "answer": "handheld barcode scanner"
          },
          {
            "frame": 121,
            "answer": "handheld barcode scanner"
          },
          {
            "frame": 122,
            "answer": "handheld barcode scanner"
          },
          {
            "frame": 123,
            "answer": "handheld barcode scanner"
          },
          {
            "frame": 124,
            "answer": "handheld barcode scanner"
          },
          {
            "frame": 125,
            "answer": "handheld barcode scanner"
          },
          {
            "frame": 126,
            "answer": "handheld barcode scanner"
          },
          {
            "frame": 127,
            "answer": "handheld barcode scanner"
          },
          {
            "frame": 128,
            "answer": "handheld barcode scanner"
          },
          {
            "frame": 129,
            "answer": "handheld barcode scanner"
          },
          {
            "frame": 130,
            "answer": "handheld barcode scanner"
          },
          {
            "frame": 131,
            "answer": "handheld barcode scanner"
          },
          {
            "frame": 132,
            "answer": "handheld barcode scanner"
          },
          {
            "frame": 133,
            "answer": "handheld barcode scanner"
          },
          {
            "frame": 134,
            "answer": "handheld barcode scanner"
          },
          {
            "frame": 135,
            "answer": "handheld barcode scanner"
          },
          {
            "frame": 136,
            "answer": "handheld barcode scanner"
          },
          {
            "frame": 137,
            "answer": "handheld barcode scanner"
          },
          {
            "frame": 138,
            "answer": "handheld barcode scanner"
          },
          {
            "frame": 139,
            "answer": "handheld barcode scanner"
          },
          {
            "frame": 140,
            "answer": "handheld barcode scanner"
          }
        ]
      },
      "watercolors": {
        "info": {
          "responsePhases": [
            {
              "start": 57,
              "source": 62
            }
          ],
          "task": "recognition",
          "title": "At the paint palette",
          "dataset": "EgoDex",
          "question": "Name the art tool in the right hand and the object holding the paint colors.",
          "terms": [
            "paintbrush",
            "watercolor palette",
            "palette"
          ]
        },
        "video": "assets/media/instructions/embodied-understanding/watercolors.mp4",
        "poster": "assets/media/instructions/embodied-understanding/watercolors.jpg",
        "fps": 10,
        "first": 57,
        "frames": [
          {
            "frame": 57,
            "answer": "slender pale-handled paintbrush, rectangular plastic palette with rows of paint wells"
          },
          {
            "frame": 58,
            "answer": "slender pale-handled paintbrush, rectangular plastic palette with multicolored wells"
          },
          {
            "frame": 59,
            "answer": "thin paintbrush, rectangular watercolor palette"
          },
          {
            "frame": 60,
            "answer": "slender paintbrush, rectangular watercolor palette"
          },
          {
            "frame": 61,
            "answer": "slender paintbrush, rectangular watercolor palette"
          },
          {
            "frame": 62,
            "answer": "slender paintbrush and rectangular watercolor palette"
          },
          {
            "frame": 63,
            "answer": "slender paintbrush, rectangular watercolor palette"
          },
          {
            "frame": 64,
            "answer": "slender paintbrush and rectangular watercolor palette"
          },
          {
            "frame": 65,
            "answer": "slender paintbrush, rectangular watercolor palette"
          },
          {
            "frame": 66,
            "answer": "slender paintbrush and rectangular watercolor palette"
          },
          {
            "frame": 67,
            "answer": "slender paintbrush, rectangular watercolor palette"
          },
          {
            "frame": 68,
            "answer": "slender paintbrush, rectangular watercolor palette"
          },
          {
            "frame": 69,
            "answer": "slender paintbrush and rectangular watercolor palette"
          },
          {
            "frame": 70,
            "answer": "slender paintbrush, rectangular watercolor palette"
          },
          {
            "frame": 71,
            "answer": "slender paintbrush, rectangular watercolor palette"
          },
          {
            "frame": 72,
            "answer": "thin paintbrush, rectangular watercolor palette"
          },
          {
            "frame": 73,
            "answer": "slender pale-handled paintbrush, rectangular plastic palette with rows of paint wells"
          },
          {
            "frame": 74,
            "answer": "slender pale-handled paintbrush, rectangular watercolor palette"
          },
          {
            "frame": 75,
            "answer": "slender pale-handled paintbrush, rectangular watercolor palette"
          },
          {
            "frame": 76,
            "answer": "slender pale-handled paintbrush, rectangular plastic palette with colored paint wells"
          },
          {
            "frame": 77,
            "answer": "slender pale-handled paintbrush, rectangular plastic palette with colored paint wells"
          },
          {
            "frame": 78,
            "answer": "slender pale-handled paintbrush, rectangular plastic palette with colored paint wells"
          },
          {
            "frame": 79,
            "answer": "thin pale-handled paintbrush, rectangular watercolor palette"
          },
          {
            "frame": 80,
            "answer": "thin paintbrush, black watercolor palette"
          },
          {
            "frame": 81,
            "answer": "slender paintbrush, rectangular watercolor palette"
          },
          {
            "frame": 82,
            "answer": "slender paintbrush, rectangular watercolor palette"
          }
        ]
      },
      "toy-clock": {
        "info": {
          "task": "localization",
          "title": "Pieces around a toy clock",
          "dataset": "EgoDex",
          "question": "Where are the clock-shaped board, the loose yellow square and the rightmost loose green piece?",
          "terms": [],
          "targets": [
            "Clock-shaped board",
            "Loose yellow square",
            "Rightmost loose green piece"
          ]
        },
        "video": "assets/media/instructions/embodied-understanding/toy-clock.mp4",
        "poster": "assets/media/instructions/embodied-understanding/toy-clock.jpg",
        "fps": 10,
        "first": 40,
        "frames": [
          {
            "frame": 40,
            "boxes": [
              [
                547,
                570,
                757,
                822
              ],
              [
                589,
                810,
                630,
                883
              ],
              [
                722,
                795,
                770,
                866
              ]
            ]
          },
          {
            "frame": 41,
            "boxes": [
              [
                547,
                565,
                755,
                820
              ],
              [
                588,
                806,
                629,
                880
              ],
              [
                722,
                792,
                767,
                861
              ]
            ]
          },
          {
            "frame": 42,
            "boxes": [
              [
                545,
                562,
                750,
                818
              ],
              [
                586,
                805,
                626,
                876
              ],
              [
                719,
                786,
                764,
                859
              ]
            ]
          },
          {
            "frame": 43,
            "boxes": [
              [
                540,
                570,
                742,
                820
              ],
              [
                580,
                810,
                620,
                881
              ],
              [
                711,
                788,
                758,
                860
              ]
            ]
          },
          {
            "frame": 44,
            "boxes": [
              [
                552,
                572,
                739,
                817
              ],
              [
                575,
                810,
                616,
                883
              ],
              [
                709,
                788,
                755,
                858
              ]
            ]
          },
          {
            "frame": 45,
            "boxes": [
              [
                542,
                565,
                742,
                820
              ],
              [
                577,
                808,
                617,
                883
              ],
              [
                711,
                788,
                757,
                860
              ]
            ]
          },
          {
            "frame": 46,
            "boxes": [
              [
                542,
                565,
                741,
                817
              ],
              [
                575,
                805,
                616,
                879
              ],
              [
                709,
                784,
                755,
                855
              ]
            ]
          },
          {
            "frame": 47,
            "boxes": [
              [
                542,
                562,
                738,
                810
              ],
              [
                575,
                802,
                616,
                876
              ],
              [
                706,
                780,
                753,
                852
              ]
            ]
          },
          {
            "frame": 48,
            "boxes": [
              [
                548,
                562,
                739,
                810
              ],
              [
                574,
                800,
                614,
                876
              ],
              [
                706,
                780,
                753,
                850
              ]
            ]
          },
          {
            "frame": 49,
            "boxes": [
              [
                552,
                562,
                739,
                803
              ],
              [
                575,
                798,
                614,
                868
              ],
              [
                706,
                773,
                753,
                845
              ]
            ]
          },
          {
            "frame": 50,
            "boxes": [
              [
                552,
                556,
                739,
                800
              ],
              [
                575,
                792,
                615,
                863
              ],
              [
                706,
                770,
                752,
                838
              ]
            ]
          },
          {
            "frame": 51,
            "boxes": [
              [
                539,
                554,
                739,
                797
              ],
              [
                575,
                788,
                614,
                858
              ],
              [
                706,
                766,
                752,
                835
              ]
            ]
          },
          {
            "frame": 52,
            "boxes": [
              [
                539,
                554,
                741,
                797
              ],
              [
                575,
                788,
                616,
                860
              ],
              [
                707,
                766,
                753,
                835
              ]
            ]
          },
          {
            "frame": 53,
            "boxes": [
              [
                539,
                554,
                744,
                797
              ],
              [
                580,
                790,
                620,
                860
              ],
              [
                711,
                766,
                758,
                838
              ]
            ]
          },
          {
            "frame": 54,
            "boxes": [
              [
                539,
                552,
                747,
                797
              ],
              [
                581,
                788,
                622,
                859
              ],
              [
                713,
                766,
                759,
                835
              ]
            ]
          },
          {
            "frame": 55,
            "boxes": [
              [
                541,
                554,
                748,
                803
              ],
              [
                583,
                790,
                625,
                863
              ],
              [
                716,
                768,
                763,
                840
              ]
            ]
          },
          {
            "frame": 56,
            "boxes": [
              [
                542,
                557,
                752,
                803
              ],
              [
                586,
                792,
                628,
                866
              ],
              [
                720,
                773,
                766,
                846
              ]
            ]
          },
          {
            "frame": 57,
            "boxes": [
              [
                542,
                557,
                756,
                806
              ],
              [
                588,
                796,
                629,
                866
              ],
              [
                722,
                775,
                768,
                848
              ]
            ]
          },
          {
            "frame": 58,
            "boxes": [
              [
                541,
                559,
                744,
                808
              ],
              [
                580,
                797,
                620,
                868
              ],
              [
                713,
                775,
                758,
                845
              ]
            ]
          },
          {
            "frame": 59,
            "boxes": [
              [
                525,
                562,
                728,
                808
              ],
              [
                567,
                802,
                606,
                873
              ],
              [
                699,
                771,
                741,
                843
              ]
            ]
          },
          {
            "frame": 60,
            "boxes": [
              [
                503,
                562,
                707,
                810
              ],
              [
                548,
                805,
                588,
                876
              ],
              [
                675,
                770,
                719,
                838
              ]
            ]
          },
          {
            "frame": 61,
            "boxes": [
              [
                492,
                565,
                692,
                808
              ],
              [
                533,
                810,
                572,
                883
              ],
              [
                660,
                768,
                702,
                838
              ]
            ]
          },
          {
            "frame": 62,
            "boxes": [
              [
                480,
                562,
                681,
                820
              ],
              [
                520,
                821,
                561,
                896
              ],
              [
                647,
                775,
                692,
                846
              ]
            ]
          },
          {
            "frame": 63,
            "boxes": [
              [
                467,
                578,
                670,
                828
              ],
              [
                508,
                835,
                547,
                908
              ],
              [
                638,
                784,
                680,
                856
              ]
            ]
          },
          {
            "frame": 64,
            "boxes": [
              [
                463,
                588,
                663,
                843
              ],
              [
                497,
                848,
                537,
                926
              ],
              [
                631,
                797,
                672,
                871
              ]
            ]
          },
          {
            "frame": 65,
            "boxes": [
              [
                472,
                588,
                659,
                850
              ],
              [
                488,
                858,
                528,
                940
              ],
              [
                625,
                805,
                669,
                879
              ]
            ]
          }
        ]
      },
      "buttons": {
        "info": {
          "task": "localization",
          "title": "Two red buttons, two positions",
          "dataset": "RoboDojo",
          "question": "Where are the three push buttons and the number 8 card?",
          "terms": [],
          "targets": [
            "Leftmost red button",
            "Middle red button",
            "Blue button",
            "Number 8 card"
          ]
        },
        "video": "assets/media/instructions/embodied-understanding/buttons.mp4",
        "poster": "assets/media/instructions/embodied-understanding/buttons.jpg",
        "fps": 25,
        "first": 0,
        "frames": [
          {
            "frame": 0,
            "boxes": [
              [
                358,
                350,
                408,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                326
              ]
            ]
          },
          {
            "frame": 1,
            "boxes": [
              [
                358,
                350,
                408,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                326
              ]
            ]
          },
          {
            "frame": 2,
            "boxes": [
              [
                358,
                350,
                408,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                327
              ]
            ]
          },
          {
            "frame": 3,
            "boxes": [
              [
                358,
                350,
                408,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                327
              ]
            ]
          },
          {
            "frame": 4,
            "boxes": [
              [
                358,
                350,
                408,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                327
              ]
            ]
          },
          {
            "frame": 5,
            "boxes": [
              [
                358,
                350,
                408,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                327
              ]
            ]
          },
          {
            "frame": 6,
            "boxes": [
              [
                358,
                350,
                408,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                327
              ]
            ]
          },
          {
            "frame": 7,
            "boxes": [
              [
                358,
                350,
                408,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                327
              ]
            ]
          },
          {
            "frame": 8,
            "boxes": [
              [
                358,
                350,
                408,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                326
              ]
            ]
          },
          {
            "frame": 9,
            "boxes": [
              [
                358,
                350,
                408,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                326
              ]
            ]
          },
          {
            "frame": 10,
            "boxes": [
              [
                358,
                350,
                408,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                327
              ]
            ]
          },
          {
            "frame": 11,
            "boxes": [
              [
                358,
                350,
                406,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                326
              ]
            ]
          },
          {
            "frame": 12,
            "boxes": [
              [
                358,
                350,
                408,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                326
              ]
            ]
          },
          {
            "frame": 13,
            "boxes": [
              [
                358,
                350,
                408,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                326
              ]
            ]
          },
          {
            "frame": 14,
            "boxes": [
              [
                358,
                350,
                408,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                327
              ]
            ]
          },
          {
            "frame": 15,
            "boxes": [
              [
                358,
                350,
                408,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                327
              ]
            ]
          },
          {
            "frame": 16,
            "boxes": [
              [
                358,
                350,
                408,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                327
              ]
            ]
          },
          {
            "frame": 17,
            "boxes": [
              [
                358,
                350,
                408,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                327
              ]
            ]
          },
          {
            "frame": 18,
            "boxes": [
              [
                358,
                350,
                408,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                327
              ]
            ]
          },
          {
            "frame": 19,
            "boxes": [
              [
                358,
                350,
                408,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                327
              ]
            ]
          },
          {
            "frame": 20,
            "boxes": [
              [
                358,
                350,
                408,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                327
              ]
            ]
          },
          {
            "frame": 21,
            "boxes": [
              [
                358,
                350,
                408,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                327
              ]
            ]
          },
          {
            "frame": 22,
            "boxes": [
              [
                358,
                350,
                408,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                327
              ]
            ]
          },
          {
            "frame": 23,
            "boxes": [
              [
                358,
                350,
                406,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                327
              ]
            ]
          },
          {
            "frame": 24,
            "boxes": [
              [
                358,
                350,
                406,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                327
              ]
            ]
          },
          {
            "frame": 25,
            "boxes": [
              [
                358,
                350,
                406,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                326
              ]
            ]
          },
          {
            "frame": 26,
            "boxes": [
              [
                358,
                350,
                408,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                327
              ]
            ]
          },
          {
            "frame": 27,
            "boxes": [
              [
                358,
                350,
                406,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                327
              ]
            ]
          },
          {
            "frame": 28,
            "boxes": [
              [
                358,
                350,
                406,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                327
              ]
            ]
          },
          {
            "frame": 29,
            "boxes": [
              [
                358,
                350,
                406,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                327
              ]
            ]
          },
          {
            "frame": 30,
            "boxes": [
              [
                358,
                350,
                406,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                327
              ]
            ]
          },
          {
            "frame": 31,
            "boxes": [
              [
                358,
                350,
                406,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                327
              ]
            ]
          },
          {
            "frame": 32,
            "boxes": [
              [
                358,
                350,
                406,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                326
              ]
            ]
          },
          {
            "frame": 33,
            "boxes": [
              [
                358,
                350,
                406,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                326
              ]
            ]
          },
          {
            "frame": 34,
            "boxes": [
              [
                358,
                350,
                406,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                326
              ]
            ]
          },
          {
            "frame": 35,
            "boxes": [
              [
                358,
                350,
                406,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                326
              ]
            ]
          },
          {
            "frame": 36,
            "boxes": [
              [
                358,
                350,
                406,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                326
              ]
            ]
          },
          {
            "frame": 37,
            "boxes": [
              [
                358,
                350,
                406,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                326
              ]
            ]
          },
          {
            "frame": 38,
            "boxes": [
              [
                358,
                350,
                406,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                326
              ]
            ]
          },
          {
            "frame": 39,
            "boxes": [
              [
                358,
                350,
                406,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                326
              ]
            ]
          },
          {
            "frame": 40,
            "boxes": [
              [
                358,
                350,
                406,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                326
              ]
            ]
          },
          {
            "frame": 41,
            "boxes": [
              [
                358,
                350,
                406,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                326
              ]
            ]
          },
          {
            "frame": 42,
            "boxes": [
              [
                358,
                350,
                406,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                326
              ]
            ]
          },
          {
            "frame": 43,
            "boxes": [
              [
                358,
                350,
                406,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                326
              ]
            ]
          },
          {
            "frame": 44,
            "boxes": [
              [
                358,
                350,
                406,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                326
              ]
            ]
          },
          {
            "frame": 45,
            "boxes": [
              [
                358,
                350,
                406,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                326
              ]
            ]
          },
          {
            "frame": 46,
            "boxes": [
              [
                359,
                350,
                406,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                327
              ]
            ]
          },
          {
            "frame": 47,
            "boxes": [
              [
                358,
                350,
                406,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                327
              ]
            ]
          },
          {
            "frame": 48,
            "boxes": [
              [
                359,
                350,
                406,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                326
              ]
            ]
          },
          {
            "frame": 49,
            "boxes": [
              [
                359,
                350,
                406,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                326
              ]
            ]
          },
          {
            "frame": 50,
            "boxes": [
              [
                359,
                350,
                406,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                327
              ]
            ]
          },
          {
            "frame": 51,
            "boxes": [
              [
                358,
                350,
                406,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                326
              ]
            ]
          },
          {
            "frame": 52,
            "boxes": [
              [
                358,
                350,
                406,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                327
              ]
            ]
          },
          {
            "frame": 53,
            "boxes": [
              [
                358,
                350,
                406,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                326
              ]
            ]
          },
          {
            "frame": 54,
            "boxes": [
              [
                358,
                350,
                406,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                327
              ]
            ]
          },
          {
            "frame": 55,
            "boxes": [
              [
                358,
                350,
                406,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                327
              ]
            ]
          },
          {
            "frame": 56,
            "boxes": [
              [
                358,
                350,
                406,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                326
              ]
            ]
          },
          {
            "frame": 57,
            "boxes": [
              [
                358,
                350,
                406,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                327
              ]
            ]
          },
          {
            "frame": 58,
            "boxes": [
              [
                358,
                350,
                406,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                326
              ]
            ]
          },
          {
            "frame": 59,
            "boxes": [
              [
                358,
                350,
                406,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                326
              ]
            ]
          },
          {
            "frame": 60,
            "boxes": [
              [
                358,
                350,
                406,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                327
              ]
            ]
          },
          {
            "frame": 61,
            "boxes": [
              [
                359,
                350,
                406,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                327
              ]
            ]
          },
          {
            "frame": 62,
            "boxes": [
              [
                358,
                350,
                406,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                327
              ]
            ]
          },
          {
            "frame": 63,
            "boxes": [
              [
                358,
                350,
                406,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                327
              ]
            ]
          },
          {
            "frame": 64,
            "boxes": [
              [
                359,
                350,
                406,
                388
              ],
              [
                475,
                350,
                525,
                388
              ],
              [
                594,
                350,
                642,
                388
              ],
              [
                463,
                266,
                538,
                327
              ]
            ]
          }
        ]
      },
      "blue-alarm-clock": {
        "info": {
          "task": "localization",
          "title": "Blue alarm clock",
          "dataset": "RynnBrain-Bench",
          "question": "Where is the blue alarm clock on the wooden shelf?",
          "terms": [],
          "targets": [
            "Blue alarm clock"
          ],
          "reference": "Referring_1718 · Frame 1140 · IoU 0.938"
        },
        "video": "assets/media/instructions/embodied-understanding/blue-alarm-clock-crop43.mp4",
        "poster": "assets/media/instructions/embodied-understanding/blue-alarm-clock-crop43.jpg",
        "fps": 25,
        "first": 1076,
        "frames": [
          {
            "frame": 1076,
            "boxes": [
              [
                444,
                402,
                590,
                738
              ]
            ]
          },
          {
            "frame": 1077,
            "boxes": [
              [
                447,
                404,
                585,
                734
              ]
            ]
          },
          {
            "frame": 1078,
            "boxes": [
              [
                449,
                402,
                586,
                731
              ]
            ]
          },
          {
            "frame": 1079,
            "boxes": [
              [
                452,
                407,
                588,
                725
              ]
            ]
          },
          {
            "frame": 1080,
            "boxes": [
              [
                453,
                407,
                583,
                720
              ]
            ]
          },
          {
            "frame": 1081,
            "boxes": [
              [
                455,
                407,
                588,
                717
              ]
            ]
          },
          {
            "frame": 1082,
            "boxes": [
              [
                456,
                407,
                592,
                712
              ]
            ]
          },
          {
            "frame": 1083,
            "boxes": [
              [
                458,
                407,
                588,
                707
              ]
            ]
          },
          {
            "frame": 1084,
            "boxes": [
              [
                459,
                407,
                583,
                703
              ]
            ]
          },
          {
            "frame": 1085,
            "boxes": [
              [
                459,
                407,
                583,
                700
              ]
            ]
          },
          {
            "frame": 1086,
            "boxes": [
              [
                461,
                409,
                580,
                700
              ]
            ]
          },
          {
            "frame": 1087,
            "boxes": [
              [
                461,
                409,
                582,
                696
              ]
            ]
          },
          {
            "frame": 1088,
            "boxes": [
              [
                461,
                409,
                575,
                693
              ]
            ]
          },
          {
            "frame": 1089,
            "boxes": [
              [
                461,
                413,
                575,
                690
              ]
            ]
          },
          {
            "frame": 1090,
            "boxes": [
              [
                461,
                413,
                575,
                686
              ]
            ]
          },
          {
            "frame": 1091,
            "boxes": [
              [
                461,
                413,
                570,
                684
              ]
            ]
          },
          {
            "frame": 1092,
            "boxes": [
              [
                461,
                413,
                564,
                679
              ]
            ]
          },
          {
            "frame": 1093,
            "boxes": [
              [
                461,
                413,
                565,
                677
              ]
            ]
          },
          {
            "frame": 1094,
            "boxes": [
              [
                461,
                413,
                565,
                670
              ]
            ]
          },
          {
            "frame": 1095,
            "boxes": [
              [
                460,
                416,
                570,
                670
              ]
            ]
          },
          {
            "frame": 1096,
            "boxes": [
              [
                461,
                418,
                564,
                670
              ]
            ]
          },
          {
            "frame": 1097,
            "boxes": [
              [
                461,
                418,
                562,
                670
              ]
            ]
          },
          {
            "frame": 1098,
            "boxes": [
              [
                460,
                418,
                562,
                670
              ]
            ]
          },
          {
            "frame": 1099,
            "boxes": [
              [
                459,
                421,
                561,
                670
              ]
            ]
          },
          {
            "frame": 1100,
            "boxes": [
              [
                459,
                423,
                561,
                670
              ]
            ]
          },
          {
            "frame": 1101,
            "boxes": [
              [
                459,
                423,
                562,
                670
              ]
            ]
          },
          {
            "frame": 1102,
            "boxes": [
              [
                458,
                423,
                560,
                670
              ]
            ]
          },
          {
            "frame": 1103,
            "boxes": [
              [
                456,
                423,
                558,
                665
              ]
            ]
          },
          {
            "frame": 1104,
            "boxes": [
              [
                455,
                423,
                558,
                667
              ]
            ]
          },
          {
            "frame": 1105,
            "boxes": [
              [
                453,
                425,
                560,
                670
              ]
            ]
          },
          {
            "frame": 1106,
            "boxes": [
              [
                453,
                423,
                559,
                670
              ]
            ]
          },
          {
            "frame": 1107,
            "boxes": [
              [
                451,
                426,
                552,
                670
              ]
            ]
          },
          {
            "frame": 1108,
            "boxes": [
              [
                449,
                426,
                550,
                670
              ]
            ]
          },
          {
            "frame": 1109,
            "boxes": [
              [
                447,
                423,
                550,
                665
              ]
            ]
          },
          {
            "frame": 1110,
            "boxes": [
              [
                445,
                423,
                547,
                670
              ]
            ]
          },
          {
            "frame": 1111,
            "boxes": [
              [
                444,
                423,
                547,
                670
              ]
            ]
          },
          {
            "frame": 1112,
            "boxes": [
              [
                442,
                423,
                542,
                665
              ]
            ]
          },
          {
            "frame": 1113,
            "boxes": [
              [
                441,
                423,
                542,
                665
              ]
            ]
          },
          {
            "frame": 1114,
            "boxes": [
              [
                439,
                423,
                540,
                660
              ]
            ]
          },
          {
            "frame": 1115,
            "boxes": [
              [
                436,
                423,
                534,
                660
              ]
            ]
          },
          {
            "frame": 1116,
            "boxes": [
              [
                434,
                423,
                530,
                665
              ]
            ]
          },
          {
            "frame": 1117,
            "boxes": [
              [
                431,
                423,
                530,
                660
              ]
            ]
          },
          {
            "frame": 1118,
            "boxes": [
              [
                430,
                423,
                528,
                660
              ]
            ]
          },
          {
            "frame": 1119,
            "boxes": [
              [
                427,
                423,
                525,
                657
              ]
            ]
          },
          {
            "frame": 1120,
            "boxes": [
              [
                424,
                423,
                525,
                657
              ]
            ]
          },
          {
            "frame": 1121,
            "boxes": [
              [
                419,
                423,
                517,
                657
              ]
            ]
          },
          {
            "frame": 1122,
            "boxes": [
              [
                415,
                420,
                514,
                657
              ]
            ]
          },
          {
            "frame": 1123,
            "boxes": [
              [
                410,
                418,
                511,
                657
              ]
            ]
          },
          {
            "frame": 1124,
            "boxes": [
              [
                405,
                416,
                508,
                652
              ]
            ]
          },
          {
            "frame": 1125,
            "boxes": [
              [
                400,
                416,
                500,
                650
              ]
            ]
          },
          {
            "frame": 1126,
            "boxes": [
              [
                396,
                415,
                490,
                648
              ]
            ]
          },
          {
            "frame": 1127,
            "boxes": [
              [
                391,
                413,
                492,
                643
              ]
            ]
          },
          {
            "frame": 1128,
            "boxes": [
              [
                385,
                410,
                490,
                646
              ]
            ]
          },
          {
            "frame": 1129,
            "boxes": [
              [
                379,
                408,
                480,
                645
              ]
            ]
          },
          {
            "frame": 1130,
            "boxes": [
              [
                373,
                407,
                475,
                643
              ]
            ]
          },
          {
            "frame": 1131,
            "boxes": [
              [
                367,
                405,
                468,
                643
              ]
            ]
          },
          {
            "frame": 1132,
            "boxes": [
              [
                361,
                405,
                464,
                640
              ]
            ]
          },
          {
            "frame": 1133,
            "boxes": [
              [
                352,
                404,
                455,
                643
              ]
            ]
          },
          {
            "frame": 1134,
            "boxes": [
              [
                345,
                402,
                460,
                640
              ]
            ]
          },
          {
            "frame": 1135,
            "boxes": [
              [
                338,
                400,
                442,
                637
              ]
            ]
          },
          {
            "frame": 1136,
            "boxes": [
              [
                330,
                399,
                438,
                635
              ]
            ]
          },
          {
            "frame": 1137,
            "boxes": [
              [
                321,
                398,
                425,
                635
              ]
            ]
          },
          {
            "frame": 1138,
            "boxes": [
              [
                312,
                398,
                411,
                632
              ]
            ]
          },
          {
            "frame": 1139,
            "boxes": [
              [
                303,
                395,
                402,
                632
              ]
            ]
          },
          {
            "frame": 1140,
            "boxes": [
              [
                291,
                392,
                395,
                630
              ]
            ]
          }
        ]
      },
      "canister": {
        "info": {
          "responsePhases": [
            {
              "start": 123,
              "source": 123
            },
            {
              "start": 127,
              "source": 127
            }
          ],
          "task": "subtask",
          "title": "From sealing the lid to setting the can down",
          "dataset": "EgoDex",
          "question": "Which subtask does the model identify as the red lid is secured?",
          "terms": [
            "Close",
            "red lid",
            "Place",
            "upright on the tabletop"
          ],
          "slow": [
            126,
            127
          ],
          "comparison": [
            127,
            131,
            "Left-hand travel"
          ]
        },
        "video": "assets/media/instructions/embodied-understanding/canister.mp4",
        "poster": "assets/media/instructions/embodied-understanding/canister.jpg",
        "fps": 10,
        "first": 123,
        "frames": [
          {
            "frame": 123,
            "answer": "Close the canister by pressing its red lid into place."
          },
          {
            "frame": 124,
            "answer": "Close the canister with its red lid."
          },
          {
            "frame": 125,
            "answer": "Close the canister by pressing its red lid into place."
          },
          {
            "frame": 126,
            "answer": "Close the canister with its red lid."
          },
          {
            "frame": 127,
            "answer": "Place the closed canister upright on the tabletop."
          },
          {
            "frame": 128,
            "answer": "Place the closed canister upright on the tabletop."
          },
          {
            "frame": 129,
            "answer": "Place the closed canister upright on the tabletop."
          },
          {
            "frame": 130,
            "answer": "Place the closed canister upright on the tabletop."
          },
          {
            "frame": 131,
            "answer": "Place the closed canister upright on the tabletop."
          },
          {
            "frame": 132,
            "answer": "Place the closed canister upright on the tabletop."
          },
          {
            "frame": 133,
            "answer": "Place the closed canister upright on the tabletop."
          },
          {
            "frame": 134,
            "answer": "Place the closed canister upright on the tabletop."
          },
          {
            "frame": 135,
            "answer": "Place the closed canister upright on the tabletop."
          },
          {
            "frame": 136,
            "answer": "Place the closed canister upright on the tabletop."
          },
          {
            "frame": 137,
            "answer": "Place the closed canister upright on the tabletop."
          },
          {
            "frame": 138,
            "answer": "Place the closed canister upright on the tabletop."
          },
          {
            "frame": 139,
            "answer": "Place the closed canister upright on the tabletop."
          },
          {
            "frame": 140,
            "answer": "Place the closed canister upright on the tabletop."
          },
          {
            "frame": 141,
            "answer": "Place the closed canister upright on the tabletop."
          },
          {
            "frame": 142,
            "answer": "Place the closed canister upright on the tabletop."
          }
        ]
      },
      "key-slot": {
        "info": {
          "responsePhases": [
            {
              "start": 104,
              "source": 104
            },
            {
              "start": 120,
              "source": 121
            }
          ],
          "task": "subtask",
          "title": "From handoff to the keyhole",
          "dataset": "RoboDojo",
          "question": "What subtask does the model identify as control of the key changes hands?",
          "terms": [
            "Pass",
            "Hand the silver key",
            "Insert",
            "fixture"
          ],
          "slow": [
            117,
            124
          ],
          "comparison": [
            120,
            127,
            "Right-wrist travel"
          ],
          "outcomes": [
            160,
            169
          ]
        },
        "video": "assets/media/instructions/embodied-understanding/key-slot.mp4",
        "poster": "assets/media/instructions/embodied-understanding/key-slot.jpg",
        "fps": 25,
        "first": 104,
        "frames": [
          {
            "frame": 104,
            "answer": "Pass the key from the left gripper to the right gripper."
          },
          {
            "frame": 105,
            "answer": "Pass the key from the left gripper to the right gripper."
          },
          {
            "frame": 106,
            "answer": "Hand the silver key from the left gripper to the right gripper."
          },
          {
            "frame": 107,
            "answer": "Pass the key from the left gripper to the right gripper."
          },
          {
            "frame": 108,
            "answer": "Pass the key from the left gripper to the right gripper."
          },
          {
            "frame": 109,
            "answer": "Pass the key from the left gripper to the right gripper."
          },
          {
            "frame": 110,
            "answer": "Pass the held silver key into the right arm's grasp from the left arm."
          },
          {
            "frame": 111,
            "answer": "Pass the silver key into the right hand before releasing it with the left hand."
          },
          {
            "frame": 112,
            "answer": "Pass the silver key into the right hand before releasing it with the left hand."
          },
          {
            "frame": 113,
            "answer": "Pass the silver key into the right hand before releasing it with the left hand."
          },
          {
            "frame": 114,
            "answer": "Pass the silver key into the right hand before releasing it with the left hand."
          },
          {
            "frame": 115,
            "answer": "Pass the silver key into the right hand before releasing it with the left hand."
          },
          {
            "frame": 116,
            "answer": "Pass the silver key into the right hand before releasing it with the left hand."
          },
          {
            "frame": 117,
            "answer": "Pass the silver key into the right hand before releasing it with the left hand."
          },
          {
            "frame": 118,
            "answer": "Pass the silver key into the right hand before releasing it with the left hand."
          },
          {
            "frame": 119,
            "answer": "Pass the silver key into the right hand before releasing it with the left hand."
          },
          {
            "frame": 120,
            "answer": "Insert the silver key into the bronze fixture's slot with the right arm."
          },
          {
            "frame": 121,
            "answer": "Insert the silver key into the round fixture's opening with the right arm."
          },
          {
            "frame": 122,
            "answer": "Insert the silver key into the round fixture's opening with the right arm."
          },
          {
            "frame": 123,
            "answer": "Insert the silver key into the round fixture's opening with the right arm."
          },
          {
            "frame": 124,
            "answer": "Insert the silver key into the bronze fixture's slot with the right arm."
          },
          {
            "frame": 125,
            "answer": "Insert the silver key into the round fixture's opening with the right arm."
          },
          {
            "frame": 126,
            "answer": "Insert the silver key into the round fixture's opening with the right arm."
          },
          {
            "frame": 127,
            "answer": "Insert the silver key into the bronze fixture's slot with the right arm."
          },
          {
            "frame": 128,
            "answer": "Insert the silver key into the round fixture's opening with the right arm."
          },
          {
            "frame": 129,
            "answer": "Insert the silver key into the round fixture's opening with the right arm."
          },
          {
            "frame": 130,
            "answer": "Insert the silver key into the round fixture's opening with the right arm."
          },
          {
            "frame": 131,
            "answer": "Insert the silver key into the opening of the round brass fixture with the right arm."
          },
          {
            "frame": 132,
            "answer": "Insert the silver key into the opening of the round brass fixture with the right arm."
          },
          {
            "frame": 133,
            "answer": "Insert the silver key into the opening of the round brass fixture with the right arm."
          },
          {
            "frame": 134,
            "answer": "Insert the silver key into the bronze fixture's slot with the right arm."
          },
          {
            "frame": 135,
            "answer": "Insert the silver key into the round fixture's opening with the right arm."
          },
          {
            "frame": 136,
            "answer": "Insert the silver key into the round fixture's opening with the right arm."
          },
          {
            "frame": 137,
            "answer": "Insert the silver key into the round fixture's opening with the right arm."
          },
          {
            "frame": 138,
            "answer": "Insert the silver key into the round fixture's opening with the right arm."
          },
          {
            "frame": 139,
            "answer": "Insert the silver key into the round fixture's opening with the right arm."
          },
          {
            "frame": 140,
            "answer": "Insert the silver key into the round fixture's opening with the right arm."
          },
          {
            "frame": 141,
            "answer": "Insert the silver key into the round fixture's opening with the right arm."
          },
          {
            "frame": 142,
            "answer": "Insert the silver key into the bronze fixture's slot with the right arm."
          },
          {
            "frame": 143,
            "answer": "Insert the silver key into the opening of the round brass fixture with the right arm."
          },
          {
            "frame": 144,
            "answer": "Insert the key into the opening of the round brass fixture with the right arm."
          }
        ]
      },
      "oven-door": {
        "info": {
          "responsePhases": [
            {
              "start": 267,
              "source": 267
            },
            {
              "start": 273,
              "source": 273
            }
          ],
          "task": "subtask",
          "title": "From setting down the tray to closing the oven",
          "dataset": "AgiBot",
          "question": "Which subtask should the robot perform now?",
          "terms": [
            "baking tray",
            "heat-resistant pad",
            "shut the oven door",
            "Close the oven door",
            "shut the oven"
          ],
          "slow": [
            272,
            273
          ],
          "comparison": [
            273,
            275,
            "Left-wrist reach"
          ]
        },
        "video": "assets/media/instructions/embodied-understanding/oven-door-crop43.mp4",
        "poster": "assets/media/instructions/embodied-understanding/oven-door-crop43.jpg",
        "fps": 10,
        "first": 267,
        "frames": [
          {
            "frame": 267,
            "answer": "Place the baking tray on the heat-resistant pad."
          },
          {
            "frame": 268,
            "answer": "Place the baking tray on the heat-resistant pad."
          },
          {
            "frame": 269,
            "answer": "Place the baking tray on the heat-resistant pad."
          },
          {
            "frame": 270,
            "answer": "Place the baking tray on the heat-resistant pad."
          },
          {
            "frame": 271,
            "answer": "Place the baking tray on the heat-resistant pad."
          },
          {
            "frame": 272,
            "answer": "Place the baking tray on the heat-resistant pad."
          },
          {
            "frame": 273,
            "answer": "Use the left gripper to shut the oven door."
          },
          {
            "frame": 274,
            "answer": "Close the oven door with the left arm."
          },
          {
            "frame": 275,
            "answer": "Close the oven door with the left arm."
          },
          {
            "frame": 276,
            "answer": "Use the left gripper to shut the oven door."
          },
          {
            "frame": 277,
            "answer": "Use the left arm to shut the oven door."
          },
          {
            "frame": 278,
            "answer": "Use the left gripper to shut the oven door."
          },
          {
            "frame": 279,
            "answer": "Use the left arm to shut the oven door."
          },
          {
            "frame": 280,
            "answer": "Use the left arm to shut the oven door."
          },
          {
            "frame": 281,
            "answer": "Use the left arm to shut the oven door."
          },
          {
            "frame": 282,
            "answer": "Use the left arm to shut the oven door."
          },
          {
            "frame": 283,
            "answer": "Use the left arm to shut the oven door."
          },
          {
            "frame": 284,
            "answer": "Use the left arm to shut the oven door."
          },
          {
            "frame": 285,
            "answer": "Use the left arm to shut the oven door."
          },
          {
            "frame": 286,
            "answer": "Use the left arm to shut the oven door."
          },
          {
            "frame": 287,
            "answer": "Use the left arm to shut the oven door."
          },
          {
            "frame": 288,
            "answer": "Use the left arm to shut the oven door."
          },
          {
            "frame": 289,
            "answer": "Use the left arm to shut the oven door."
          },
          {
            "frame": 290,
            "answer": "Use the left arm to shut the oven door."
          },
          {
            "frame": 291,
            "answer": "Use the left arm to shut the oven door."
          },
          {
            "frame": 292,
            "answer": "Use the left arm to shut the oven door."
          },
          {
            "frame": 293,
            "answer": "Use the left arm to shut the oven door."
          },
          {
            "frame": 294,
            "answer": "Use the left arm to shut the oven door."
          },
          {
            "frame": 295,
            "answer": "Use the left arm to shut the oven door."
          },
          {
            "frame": 296,
            "answer": "Use the left arm to shut the oven door."
          },
          {
            "frame": 297,
            "answer": "Use the left arm to shut the oven door."
          },
          {
            "frame": 298,
            "answer": "Use the left arm to shut the oven door."
          },
          {
            "frame": 299,
            "answer": "Use the left arm to shut the oven door."
          },
          {
            "frame": 300,
            "answer": "Use the left arm to shut the oven door."
          },
          {
            "frame": 301,
            "answer": "Use the left arm to shut the oven door."
          },
          {
            "frame": 302,
            "answer": "Use the left arm to shut the oven door."
          },
          {
            "frame": 303,
            "answer": "Use the left arm to shut the oven door."
          },
          {
            "frame": 304,
            "answer": "Use the left arm to shut the oven door."
          },
          {
            "frame": 305,
            "answer": "Use the left arm to shut the oven door."
          },
          {
            "frame": 306,
            "answer": "Use the left arm to shut the oven door."
          },
          {
            "frame": 307,
            "answer": "Use the left arm to shut the oven door."
          },
          {
            "frame": 308,
            "answer": "Use the left arm to shut the oven door."
          },
          {
            "frame": 309,
            "answer": "Use the left arm to shut the oven door."
          },
          {
            "frame": 310,
            "answer": "Use the left arm to shut the oven door."
          },
          {
            "frame": 311,
            "answer": "Use the left arm to shut the oven door."
          },
          {
            "frame": 312,
            "answer": "Use the left arm to shut the oven door."
          },
          {
            "frame": 313,
            "answer": "Use the left arm to shut the oven door."
          },
          {
            "frame": 314,
            "answer": "Use the left arm to shut the oven door."
          },
          {
            "frame": 315,
            "answer": "Use the left arm to shut the oven door."
          },
          {
            "frame": 316,
            "answer": "Use the left arm to shut the oven door."
          },
          {
            "frame": 317,
            "answer": "Use the left arm to shut the oven door."
          },
          {
            "frame": 318,
            "answer": "Use the left arm to shut the oven door."
          },
          {
            "frame": 319,
            "answer": "Use the left arm to shut the oven door."
          },
          {
            "frame": 320,
            "answer": "Use the left arm to shut the oven door."
          },
          {
            "frame": 321,
            "answer": "Use the left arm to shut the oven door."
          },
          {
            "frame": 322,
            "answer": "Use the left arm to shut the oven door."
          },
          {
            "frame": 323,
            "answer": "Use the left arm to shut the oven door."
          },
          {
            "frame": 324,
            "answer": "Use the left arm to shut the oven door."
          },
          {
            "frame": 325,
            "answer": "Use the left arm to shut the oven door."
          },
          {
            "frame": 326,
            "answer": "Use the left arm to shut the oven door."
          },
          {
            "frame": 327,
            "answer": "Use the left arm to shut the oven door."
          },
          {
            "frame": 328,
            "answer": "Use the left gripper to shut the oven door."
          }
        ]
      },
      "sweep": {
        "info": {
          "responsePhases": [
            {
              "start": 308,
              "source": 308
            }
          ],
          "task": "prediction",
          "title": "Across the dustpan lip",
          "dataset": "RoboDojo",
          "question": "Predict a plausible course for the small turquoise cube-shaped block over this subtask, including any change or lack of change.",
          "terms": [
            "inside the dustpan",
            "inside its basin",
            "inside the basin",
            "inside the pan",
            "inside it",
            "in the pan",
            "into the dustpan",
            "over the pan lip"
          ],
          "slow": [
            330,
            334
          ],
          "outcomes": [
            360,
            380
          ]
        },
        "video": "assets/media/instructions/embodied-understanding/sweep.mp4",
        "poster": "assets/media/instructions/embodied-understanding/sweep.jpg",
        "fps": 25,
        "first": 308,
        "evidence": {
          "360": "assets/media/instructions/embodied-understanding/sweep-after-360.png",
          "380": "assets/media/instructions/embodied-understanding/sweep-after-380.png"
        },
        "frames": [
          {
            "frame": 308,
            "answer": "Starts on the tabletop outside the dustpan, is displaced by brush strokes, and ends inside the dustpan."
          },
          {
            "frame": 309,
            "answer": "Starts on the tabletop, is displaced toward and over the pan lip, and ends visibly resting inside the pan."
          },
          {
            "frame": 310,
            "answer": "Starts on the tabletop, is displaced toward and over the pan lip, and ends visibly resting inside the pan."
          },
          {
            "frame": 311,
            "answer": "Starts on the tabletop, is displaced toward and over the pan lip, and ends visibly resting inside the pan."
          },
          {
            "frame": 312,
            "answer": "Starts on the tabletop, is displaced toward and over the pan lip, and ends visibly resting inside the pan."
          },
          {
            "frame": 313,
            "answer": "Starts on the tabletop, moves toward the pan under brush contact, and ends inside it."
          },
          {
            "frame": 314,
            "answer": "Starts on the tabletop outside the dustpan, is displaced leftward by brush strokes, and ends inside the pan."
          },
          {
            "frame": 315,
            "answer": "Starts on the tabletop, moves toward the dustpan under brush strokes, and ends inside its basin."
          },
          {
            "frame": 316,
            "answer": "Starts on the tabletop outside the dustpan, is displaced leftward by brush strokes, and ends inside the pan."
          },
          {
            "frame": 317,
            "answer": "Starts on the tabletop outside the dustpan, is displaced leftward by brush strokes, and ends inside the pan."
          },
          {
            "frame": 318,
            "answer": "Starts on the tabletop outside the dustpan, is displaced leftward by brush strokes, and ends inside the dustpan."
          },
          {
            "frame": 319,
            "answer": "Starts on the tabletop outside the dustpan, is displaced leftward by brush strokes, and ends inside the dustpan."
          },
          {
            "frame": 320,
            "answer": "Starts on the tabletop outside the dustpan, is displaced leftward by brush strokes, and ends inside the dustpan."
          },
          {
            "frame": 321,
            "answer": "Starts on the tabletop outside the dustpan, is swept leftward, and ends inside the pan."
          },
          {
            "frame": 322,
            "answer": "Starts on the tabletop, moves toward the dustpan under brush strokes, and ends inside its basin."
          },
          {
            "frame": 323,
            "answer": "Moves from the tabletop across the dustpan lip and ends inside the basin."
          },
          {
            "frame": 324,
            "answer": "Starts on the tabletop outside the dustpan, is displaced leftward by the brush, and ends inside the dustpan."
          },
          {
            "frame": 325,
            "answer": "Moves from the tabletop across the dustpan lip during sweeping and ends visibly inside the pan."
          },
          {
            "frame": 326,
            "answer": "Starts on the tabletop, moves toward the dustpan under brush strokes, and ends inside its basin."
          },
          {
            "frame": 327,
            "answer": "Starts on the tabletop outside the dustpan, is swept leftward, and ends inside the pan."
          },
          {
            "frame": 328,
            "answer": "Starts on the tabletop, moves toward the dustpan under brush strokes, and ends inside its basin."
          },
          {
            "frame": 329,
            "answer": "Starts on the tabletop outside the dustpan, is displaced leftward by brush strokes, and ends inside the dustpan."
          },
          {
            "frame": 330,
            "answer": "Starts on the tabletop outside the dustpan, is displaced leftward by brush strokes, and ends inside the pan."
          },
          {
            "frame": 331,
            "answer": "Starts on the tabletop outside the dustpan, is swept leftward, and ends inside the pan."
          },
          {
            "frame": 332,
            "answer": "Starts on the tabletop outside the dustpan, is swept leftward, and ends inside the pan."
          },
          {
            "frame": 333,
            "answer": "Starts on the tabletop, is swept toward the pan lip, and ends inside the dustpan."
          },
          {
            "frame": 334,
            "answer": "Starts on the tabletop, is swept toward the pan lip, and ends inside the dustpan."
          },
          {
            "frame": 335,
            "answer": "Starts on the tabletop, is swept toward the pan lip, and ends inside the dustpan."
          },
          {
            "frame": 336,
            "answer": "Starts on the tabletop, is swept toward the pan lip, and ends inside the dustpan."
          },
          {
            "frame": 337,
            "answer": "Starts on the tabletop, is swept toward the pan lip, and ends inside the dustpan."
          },
          {
            "frame": 338,
            "answer": "Starts on the tabletop, is swept toward the pan lip, and ends inside the dustpan."
          },
          {
            "frame": 339,
            "answer": "Starts on the tabletop, is swept toward the pan lip, and ends inside the dustpan."
          },
          {
            "frame": 340,
            "answer": "Starts on the tabletop, is swept toward the pan lip, and ends inside the dustpan."
          },
          {
            "frame": 341,
            "answer": "Starts on the tabletop, is swept toward the pan lip, and ends inside the dustpan."
          },
          {
            "frame": 342,
            "answer": "Starts on the tabletop, is swept toward the pan lip, and ends inside the dustpan."
          },
          {
            "frame": 343,
            "answer": "Starts on the tabletop, is swept toward the pan lip, and ends inside the dustpan."
          },
          {
            "frame": 344,
            "answer": "Starts on the tabletop, is swept toward the pan lip, and ends inside the dustpan."
          },
          {
            "frame": 345,
            "answer": "Starts on the tabletop, is swept toward the pan lip, and ends inside the dustpan."
          },
          {
            "frame": 346,
            "answer": "Starts on the tabletop, is swept toward the pan lip, and ends inside the dustpan."
          },
          {
            "frame": 347,
            "answer": "Starts on the tabletop, is swept toward the pan lip, and ends inside the dustpan."
          },
          {
            "frame": 348,
            "answer": "Starts on the tabletop, is swept toward the pan lip, and ends inside the dustpan."
          },
          {
            "frame": 349,
            "answer": "Starts on the tabletop, is swept toward the pan lip, and ends inside the dustpan."
          },
          {
            "frame": 350,
            "answer": "Starts on the tabletop, is swept toward the pan lip, and ends inside the dustpan."
          },
          {
            "frame": 351,
            "answer": "Starts on the tabletop, is swept toward the pan lip, and ends inside the dustpan."
          },
          {
            "frame": 352,
            "answer": "Starts on the tabletop, is swept toward the pan lip, and ends inside the dustpan."
          },
          {
            "frame": 353,
            "answer": "Starts on the tabletop, is swept leftward, and ends inside the dustpan."
          },
          {
            "frame": 354,
            "answer": "Starts on the tabletop, moves toward the dustpan under brush strokes, and ends inside its basin."
          },
          {
            "frame": 355,
            "answer": "Starts on the tabletop, is swept toward the pan lip, and ends inside the dustpan."
          },
          {
            "frame": 356,
            "answer": "Starts on the tabletop, is swept toward the pan lip, and ends inside the dustpan."
          },
          {
            "frame": 357,
            "answer": "Starts on the tabletop, is swept toward the pan lip, and ends inside the dustpan."
          }
        ]
      },
      "pillowcase": {
        "info": {
          "responsePhases": [
            {
              "start": 4308,
              "source": 4308
            }
          ],
          "task": "prediction",
          "title": "Pulling away a fabric cover",
          "dataset": "ABC-130k",
          "question": "Predict a plausible course for the blue-gray fabric pillowcase over this subtask, including any change or lack of change.",
          "terms": [
            "gathered to the right",
            "separated from the pillow",
            "gathered on the work surface"
          ],
          "outcomes": [
            4540,
            4635
          ]
        },
        "video": "assets/media/instructions/embodied-understanding/pillowcase-crop43.mp4",
        "poster": "assets/media/instructions/embodied-understanding/pillowcase-crop43.jpg",
        "fps": 30,
        "first": 4308,
        "evidence": {
          "4540": "assets/media/instructions/embodied-understanding/pillowcase-after-4540-crop43.jpg",
          "4635": "assets/media/instructions/embodied-understanding/pillowcase-after-4635-crop43.jpg"
        },
        "frames": [
          {
            "frame": 4308,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends separated from the pillow and gathered to the right."
          },
          {
            "frame": 4309,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends separated from the pillow and gathered on the work surface."
          },
          {
            "frame": 4310,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4311,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4312,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends separated from the pillow and gathered to the right."
          },
          {
            "frame": 4313,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4314,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends separated from the pillow and gathered on the work surface."
          },
          {
            "frame": 4315,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends separated from the pillow and gathered to the right."
          },
          {
            "frame": 4316,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends separated from the pillow and gathered on the work surface."
          },
          {
            "frame": 4317,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends separated from the pillow and gathered on the work surface."
          },
          {
            "frame": 4318,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends separated from the pillow and gathered on the work surface."
          },
          {
            "frame": 4319,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends separated from the pillow and gathered on the work surface."
          },
          {
            "frame": 4320,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends separated from the pillow and gathered on the work surface."
          },
          {
            "frame": 4321,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends separated from the pillow and gathered on the work surface."
          },
          {
            "frame": 4322,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4323,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends separated from the pillow and gathered on the work surface."
          },
          {
            "frame": 4324,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4325,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4326,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4327,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4328,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4329,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4330,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4331,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4332,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4333,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4334,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4335,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4336,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4337,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4338,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4339,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4340,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4341,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4342,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4343,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4344,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4345,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4346,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4347,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4348,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4349,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4350,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4351,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4352,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4353,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4354,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4355,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4356,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4357,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4358,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4359,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4360,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4361,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4362,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4363,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4364,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4365,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4366,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4367,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4368,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4369,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4370,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4371,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4372,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4373,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4374,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4375,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4376,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4377,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4378,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4379,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4380,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4381,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4382,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4383,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4384,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          },
          {
            "frame": 4385,
            "answer": "The blue-gray fabric cover begins draped over the pale pillow. The grippers repeatedly grasp and pull it away from the pillow; it ends gathered to the right of the exposed pillow."
          }
        ]
      },
      "tissue-box": {
        "info": {
          "responsePhases": [
            {
              "start": 404,
              "source": 404
            }
          ],
          "task": "prediction",
          "title": "Closing the tissue compartment",
          "dataset": "AgiBot",
          "question": "Over the current subtask, how might the brown cardboard tissue box change or move? It may also remain unchanged.",
          "terms": [
            "starts open",
            "closed position",
            "box is closed"
          ],
          "slow": [
            413,
            414
          ],
          "outcomes": [
            434,
            440
          ]
        },
        "video": "assets/media/instructions/embodied-understanding/tissue-box-crop43.mp4",
        "poster": "assets/media/instructions/embodied-understanding/tissue-box-crop43.jpg",
        "fps": 10,
        "first": 404,
        "evidence": {
          "434": "assets/media/instructions/embodied-understanding/tissue-box-after-434-crop43.jpg",
          "440": "assets/media/instructions/embodied-understanding/tissue-box-after-440-crop43.jpg"
        },
        "frames": [
          {
            "frame": 404,
            "answer": "The box starts open with the blue tissue package inside, and the left arm moves the lid downward until the box is closed."
          },
          {
            "frame": 405,
            "answer": "The box starts open with the blue tissue package inside, and the left arm moves the lid downward until the box is closed."
          },
          {
            "frame": 406,
            "answer": "The box starts open with the blue tissue package inside, and the left arm moves the lid downward until the box is closed."
          },
          {
            "frame": 407,
            "answer": "The box starts open with the blue tissue package inside, and the left arm moves the lid downward until the box is closed."
          },
          {
            "frame": 408,
            "answer": "The box starts open with the blue tissue package inside, and the left arm moves the lid downward until the box is closed."
          },
          {
            "frame": 409,
            "answer": "The box starts open with the blue tissue package inside, and the left arm moves the lid downward until the box is closed."
          },
          {
            "frame": 410,
            "answer": "The box starts open with the blue tissue package inside, and the left arm moves the lid downward until the box is closed."
          },
          {
            "frame": 411,
            "answer": "The box starts open with the blue tissue package inside, and the left arm moves the lid downward until the box is closed."
          },
          {
            "frame": 412,
            "answer": "The box starts open with the blue tissue package inside, and the left arm moves the lid downward until the box is closed."
          },
          {
            "frame": 413,
            "answer": "The box starts open with the blue tissue package inside, and the left arm moves the lid downward until the box is closed."
          },
          {
            "frame": 414,
            "answer": "The box starts open with the blue tissue package inside, and the left arm moves the lid downward until the box is closed."
          },
          {
            "frame": 415,
            "answer": "The box starts open with the blue tissue package inside, and the left arm moves the top panel down until the box is closed."
          },
          {
            "frame": 416,
            "answer": "The box starts open with the blue tissue package inside, and its top panel is lowered to a closed position by the end of the segment."
          },
          {
            "frame": 417,
            "answer": "The box starts open with the blue tissue package inside, and its top panel is lowered to a closed position by the end of the segment."
          },
          {
            "frame": 418,
            "answer": "The box starts open with the blue tissue package inside, and its top panel is lowered to a closed position by the end of the segment."
          },
          {
            "frame": 419,
            "answer": "The box starts open with the blue tissue package inside, and its top panel is moved down to a closed position."
          },
          {
            "frame": 420,
            "answer": "The box starts open with the blue tissue package inside, and its top panel is moved down to a closed position."
          },
          {
            "frame": 421,
            "answer": "The box starts open with the blue tissue package inside, and its top panel is lowered to a closed position by the end of the segment."
          },
          {
            "frame": 422,
            "answer": "The box starts open with the blue tissue package inside, and its top panel is lowered to a closed position by the end of the segment."
          },
          {
            "frame": 423,
            "answer": "The box starts open with the blue tissue package inside, and its top panel is lowered to a closed position by the end of the segment."
          }
        ]
      }
    }
  }
};
