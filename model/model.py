import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import roi_align


EdgeType = Tuple[str, str, str]


class AdaptiveHeteroLayer(nn.Module):
    def __init__(
        self,
        in_dims: Dict[str, int],
        hidden_dim: int,
        edge_types: List[EdgeType],
        adaptive_edges: bool = False,
        select_edge_types: Optional[List[EdgeType]] = None,
        edge_keep_ratio: float = 1.0,
        project_input: bool = True,
    ) -> None:
        super().__init__()

        if not 0.0 < edge_keep_ratio <= 1.0:
            raise ValueError(
                f"edge_keep_ratio must be in (0, 1], got {edge_keep_ratio}"
            )

        self.hidden_dim = hidden_dim
        self.adaptive_edges = adaptive_edges
        self.edge_types = edge_types

        self.select_edge_types: List[EdgeType] = list(select_edge_types or [])
        self.edge_keep_ratio = edge_keep_ratio
        for edge_type in self.select_edge_types:
            if edge_type not in edge_types:
                raise ValueError(f"select_edge_types contains {edge_type}, which is not in edge_types.")
        if (
            self.select_edge_types
            and self.edge_keep_ratio < 1.0
            and not adaptive_edges
        ):
            raise ValueError(
                "Edge selection relies on candidate weights, so a layer with adaptive_edges=False cannot do it."
            )

        self.relation_keys = {
            edge_type: "__".join(edge_type) for edge_type in edge_types
        }

        self.project_input = project_input
        if self.project_input:
            self.node_proj = nn.ModuleDict({
                node_type: nn.Linear(in_dim, hidden_dim, bias=True)
                for node_type, in_dim in in_dims.items()
            })
        else:
            for node_type, in_dim in in_dims.items():
                if in_dim != hidden_dim:
                    raise ValueError(
                        f"When project_input=False, the input dimension of {node_type} must equal "
                        f"hidden_dim={hidden_dim}, got {in_dim}."
                    )

        self.msg_proj = nn.ModuleDict({
            self.relation_keys[edge_type]: nn.Linear(
                hidden_dim, hidden_dim, bias=False
            )
            for edge_type in edge_types
        })

        self.norms = nn.ModuleDict({
            node_type: nn.LayerNorm(hidden_dim)
            for node_type in in_dims
        })

        if self.adaptive_edges:
            self.same_scale_edge = nn.ModuleDict()

            self.cross_query = nn.ModuleDict()
            self.cross_key = nn.ModuleDict()

            self.update_rate = nn.ParameterDict()

            for edge_type in edge_types:
                key = self.relation_keys[edge_type]
                src_type, _, dst_type = edge_type

                if src_type == dst_type:
                    self.same_scale_edge[key] = nn.Linear(
                        hidden_dim, 1, bias=True
                    )
                else:
                    self.cross_query[key] = nn.Linear(
                        hidden_dim, hidden_dim, bias=False
                    )
                    self.cross_key[key] = nn.Linear(
                        hidden_dim, hidden_dim, bias=False
                    )

                self.update_rate[key] = nn.Parameter(torch.tensor(0.0))

    @torch.no_grad()
    def _select_edges(
        self,
        candidate_weights: torch.Tensor,
        pair_index: torch.Tensor,
        num_graphs: int,
    ) -> torch.Tensor:

        num_edges = candidate_weights.numel() // num_graphs
        num_pairs = pair_index.size(1)
        scores = candidate_weights.detach().reshape(num_graphs, num_edges)

        pair_scores = 0.5 * (scores[:, pair_index[0]] + scores[:, pair_index[1]])

        num_keep = max(1, math.ceil(self.edge_keep_ratio * num_pairs - 1e-8))
        top_index = pair_scores.topk(num_keep, dim=1).indices

        keep_pairs = torch.zeros_like(pair_scores).scatter_(1, top_index, 1.0) > 0
        keep_mask = torch.zeros(
            num_graphs, num_edges, dtype=torch.bool, device=scores.device
        )
        keep_mask[:, pair_index[0]] = keep_pairs
        keep_mask[:, pair_index[1]] = keep_pairs
        return keep_mask.reshape(-1)

    def forward(
        self,
        x_dict: Dict[str, torch.Tensor],
        edge_index_dict: Dict[EdgeType, torch.Tensor],
        prev_edge_weight_dict: Optional[Dict[EdgeType, torch.Tensor]] = None,
        num_graphs: Optional[int] = None,
        edge_pair_dict: Optional[Dict[EdgeType, torch.Tensor]] = None,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[EdgeType, torch.Tensor]]:

        if self.project_input:
            h_dict = {
                node_type: self.node_proj[node_type](features)
                for node_type, features in x_dict.items()
            }
        else:
            h_dict = dict(x_dict)

        edge_weight_dict: Dict[EdgeType, torch.Tensor] = {}

        keep_mask_dict: Dict[EdgeType, torch.Tensor] = {}

        for edge_type, edge_index in edge_index_dict.items():
            src_type, _, dst_type = edge_type
            src_idx, dst_idx = edge_index
            relation_key = self.relation_keys[edge_type]

            if not self.adaptive_edges:
                weights = h_dict[src_type].new_ones(edge_index.size(1))
                edge_weight_dict[edge_type] = weights
                continue

            src_features = h_dict[src_type][src_idx]
            dst_features = h_dict[dst_type][dst_idx]

            if prev_edge_weight_dict is None:
                prev_weights = src_features.new_ones(edge_index.size(1))
            else:
                prev_weights = prev_edge_weight_dict[edge_type]

            if src_type == dst_type:
                pair_features = src_features * dst_features

                logits = self.same_scale_edge[relation_key](
                    pair_features
                ).squeeze(-1)
                candidate_weights = torch.sigmoid(logits)
            else:
                query = self.cross_query[relation_key](dst_features)
                key_features = self.cross_key[relation_key](src_features)

                attention_score = (
                    query * key_features
                ).sum(dim=-1) / math.sqrt(self.hidden_dim)

                candidate_weights = torch.sigmoid(attention_score)

            if edge_type in self.select_edge_types and self.edge_keep_ratio < 1.0:
                if num_graphs is None or edge_pair_dict is None:
                    raise ValueError("Edge selection requires num_graphs and edge_pair_dict.")
                if edge_type not in edge_pair_dict:
                    raise ValueError(f"edge_pair_dict is missing edge type {edge_type}.")
                keep_mask_dict[edge_type] = self._select_edges(
                    candidate_weights,
                    edge_pair_dict[edge_type],
                    num_graphs,
                )

            eta = torch.sigmoid(self.update_rate[relation_key])
            weights = (
                (1.0 - eta) * prev_weights
                + eta * candidate_weights
            )
            edge_weight_dict[edge_type] = weights

        agg_dict = {
            node_type: torch.zeros_like(features)
            for node_type, features in h_dict.items()
        }

        for edge_type, edge_index in edge_index_dict.items():
            src_type, _, dst_type = edge_type
            src_idx, dst_idx = edge_index
            relation_key = self.relation_keys[edge_type]

            weights = edge_weight_dict[edge_type]

            keep_mask = keep_mask_dict.get(edge_type)
            if keep_mask is not None:
                keep_mask = keep_mask.to(weights.dtype)
                weights = weights * keep_mask

            transformed_src = self.msg_proj[relation_key](h_dict[src_type])
            messages = transformed_src[src_idx] * weights.unsqueeze(-1)

            num_dst_nodes = h_dict[dst_type].size(0)

            message_sum = h_dict[dst_type].new_zeros(
                (num_dst_nodes, self.hidden_dim)
            )
            message_sum = message_sum.index_add(0, dst_idx, messages)

            if keep_mask is None:
                edge_count = h_dict[dst_type].new_ones((dst_idx.numel(), 1))
            else:
                edge_count = keep_mask.to(message_sum.dtype).unsqueeze(-1)
            degree = h_dict[dst_type].new_zeros((num_dst_nodes, 1))
            degree = degree.index_add(0, dst_idx, edge_count)
            relation_message = message_sum / degree.clamp_min(1.0)

            agg_dict[dst_type] = agg_dict[dst_type] + relation_message

        out_dict: Dict[str, torch.Tensor] = {}
        for node_type, node_features in h_dict.items():
            updated = self.norms[node_type](
                node_features + agg_dict[node_type]
            )
            out_dict[node_type] = F.relu(updated)

        return out_dict, edge_weight_dict


class MicroExpressionModel(nn.Module):

    def __init__(
        self,
        num_classes: int,
        sequence_length: int = 32,
        c_img: int = 1,
        c_flow: int = 2,
        hidden_dim: int = 128,
        edge_keep_ratio: float = 0.8,
        num_hetero_layers: int = 3,
    ) -> None:

        super().__init__()

        if num_hetero_layers < 1:
            raise ValueError(
                f"num_hetero_layers must be at least 1, got {num_hetero_layers}"
            )

        self.sequence_length = sequence_length
        self.c_img = c_img
        self.c_flow = c_flow
        self.hidden_dim = hidden_dim
        self.edge_keep_ratio = edge_keep_ratio
        self.num_hetero_layers = num_hetero_layers

        self.global_cnn = nn.Sequential(
            nn.Conv2d(c_img + c_flow, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.global_dim = 128

        self.roi_size = (24, 24)
        self.region_cnn = nn.Sequential(
            nn.Conv2d(c_img + c_flow, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.region_dim = 64

        self.landmark_dim = c_img + c_flow

        self.edge_types: List[EdgeType] = [
            ("landmark", "semantic", "landmark"),
            ("region", "semantic", "region"),
            ("landmark", "in", "region"),
            ("region", "contains", "landmark"),
            ("region", "linked_to", "global"),
            ("global", "linked_to", "region"),
        ]

        select_edge_types = [("landmark", "semantic", "landmark")]

        self.hetero_layers = nn.ModuleList()
        for layer_idx in range(self.num_hetero_layers):
            if layer_idx == 0:
                layer_in_dims = {
                    "landmark": self.landmark_dim,
                    "region": self.region_dim,
                    "global": self.global_dim,
                }
            else:
                layer_in_dims = {
                    "landmark": self.hidden_dim,
                    "region": self.hidden_dim,
                    "global": self.hidden_dim,
                }

            self.hetero_layers.append(
                AdaptiveHeteroLayer(
                    in_dims=layer_in_dims,
                    hidden_dim=self.hidden_dim,
                    edge_types=self.edge_types,
                    adaptive_edges=True,
                    select_edge_types=select_edge_types,
                    edge_keep_ratio=self.edge_keep_ratio,
                    project_input=(layer_idx == 0),
                )
            )

        self.fused_dim = self.hidden_dim * 3

        self.lstm = nn.LSTM(
            input_size=self.fused_dim,
            hidden_size=256,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
        )

        self.classifier = nn.Linear(512, num_classes)

        self._build_base_graph_edges()

    def _build_base_graph_edges(self) -> None:
        self.regions_idx = [
            list(range(0, 17)),
            list(range(17, 22)),
            list(range(22, 27)),
            list(range(27, 36)),
            list(range(36, 42)),
            list(range(42, 48)),
            list(range(48, 68)),
        ]

        lmk_sem_edges = []
        for region in self.regions_idx:
            for idx in range(len(region) - 1):
                u, v = region[idx], region[idx + 1]
                lmk_sem_edges.extend([[u, v], [v, u]])

        cross_links = [(21, 22), (39, 42), (31, 48), (35, 54), (41, 67)]
        for u, v in cross_links:
            lmk_sem_edges.extend([[u, v], [v, u]])

        base_lmk_sem = torch.tensor(
            lmk_sem_edges, dtype=torch.long
        ).t().contiguous()

        pair_slots: Dict[Tuple[int, int], List[int]] = {}
        for edge_id, (u, v) in enumerate(lmk_sem_edges):
            pair_slots.setdefault((min(u, v), max(u, v)), []).append(edge_id)
        for slots in pair_slots.values():
            if len(slots) != 2:
                raise RuntimeError("Each landmark edge must correspond to exactly two directed edges.")
        lmk_sem_pairs = torch.tensor(
            list(pair_slots.values()), dtype=torch.long
        ).t().contiguous()

        reg_links = [(1, 4), (2, 5), (4, 3), (5, 3), (3, 6), (6, 0)]

        reg_sem_edges = []
        for u, v in reg_links:
            reg_sem_edges.extend([[u, v], [v, u]])

        base_reg_sem = torch.tensor(
            reg_sem_edges, dtype=torch.long
        ).t().contiguous()

        l2r_edges, r2l_edges = [], []
        for region_idx, region in enumerate(self.regions_idx):
            for landmark_idx in region:
                l2r_edges.append([landmark_idx, region_idx])
                r2l_edges.append([region_idx, landmark_idx])

        base_l2r = torch.tensor(
            l2r_edges, dtype=torch.long
        ).t().contiguous()
        base_r2l = torch.tensor(
            r2l_edges, dtype=torch.long
        ).t().contiguous()

        base_r2g = torch.tensor(
            [[region_idx, 0] for region_idx in range(7)],
            dtype=torch.long,
        ).t().contiguous()
        base_g2r = torch.tensor(
            [[0, region_idx] for region_idx in range(7)],
            dtype=torch.long,
        ).t().contiguous()

        self.register_buffer("base_lmk_sem", base_lmk_sem)
        self.register_buffer("lmk_sem_pairs", lmk_sem_pairs, persistent=False)
        self.register_buffer("base_reg_sem", base_reg_sem)
        self.register_buffer("base_l2r", base_l2r)
        self.register_buffer("base_r2l", base_r2l)
        self.register_buffer("base_r2g", base_r2g)
        self.register_buffer("base_g2r", base_g2r)

    @staticmethod
    def _batch_edge_index(
        base_edge_index: torch.Tensor,
        num_src_nodes: int,
        num_dst_nodes: int,
        batch_size: int,
    ) -> torch.Tensor:
        num_edges = base_edge_index.size(1)
        batched_edge_index = base_edge_index.repeat(1, batch_size)

        src_offsets = (
            torch.arange(batch_size, device=base_edge_index.device)
            .repeat_interleave(num_edges)
            * num_src_nodes
        )
        dst_offsets = (
            torch.arange(batch_size, device=base_edge_index.device)
            .repeat_interleave(num_edges)
            * num_dst_nodes
        )

        batched_edge_index = batched_edge_index.clone()
        batched_edge_index[0] += src_offsets
        batched_edge_index[1] += dst_offsets
        return batched_edge_index

    def _build_batched_edge_index_dict(
        self, num_graphs: int
    ) -> Dict[EdgeType, torch.Tensor]:
        return {
            ("landmark", "semantic", "landmark"): self._batch_edge_index(
                self.base_lmk_sem, 68, 68, num_graphs
            ),
            ("region", "semantic", "region"): self._batch_edge_index(
                self.base_reg_sem, 7, 7, num_graphs
            ),
            ("landmark", "in", "region"): self._batch_edge_index(
                self.base_l2r, 68, 7, num_graphs
            ),
            ("region", "contains", "landmark"): self._batch_edge_index(
                self.base_r2l, 7, 68, num_graphs
            ),
            ("region", "linked_to", "global"): self._batch_edge_index(
                self.base_r2g, 7, 1, num_graphs
            ),
            ("global", "linked_to", "region"): self._batch_edge_index(
                self.base_g2r, 1, 7, num_graphs
            ),
        }

    @staticmethod
    def _sample_landmark_features(
        fused_imgs: torch.Tensor,
        landmarks: torch.Tensor,
    ) -> torch.Tensor:

        grid = (landmarks * 2.0 - 1.0).to(fused_imgs.dtype).unsqueeze(2)
        sampled = F.grid_sample(
            fused_imgs,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )
        return sampled.squeeze(-1).permute(0, 2, 1).reshape(
            -1, fused_imgs.size(1)
        )

    def _extract_region_features(
        self,
        fused_imgs: torch.Tensor,
        landmarks: torch.Tensor,
        image_height: int,
        image_width: int,
    ) -> torch.Tensor:
        num_frames = fused_imgs.size(0)
        device = fused_imgs.device
        dtype = fused_imgs.dtype

        rois = []
        scale = landmarks.new_tensor([image_width, image_height])

        for frame_idx in range(num_frames):
            frame_landmarks = landmarks[frame_idx] * scale

            for region_indices in self.regions_idx:
                region_index_tensor = torch.tensor(
                    region_indices, device=device, dtype=torch.long
                )
                points = frame_landmarks[region_index_tensor]

                x1 = (points[:, 0].min() - 2.0).clamp(0, image_width - 1)
                y1 = (points[:, 1].min() - 2.0).clamp(0, image_height - 1)
                x2 = (points[:, 0].max() + 2.0).clamp(0, image_width)
                y2 = (points[:, 1].max() + 2.0).clamp(0, image_height)


                x2 = torch.minimum(
                    torch.maximum(x2, x1 + 1.0),
                    x2.new_tensor(float(image_width)),
                )
                y2 = torch.minimum(
                    torch.maximum(y2, y1 + 1.0),
                    y2.new_tensor(float(image_height)),
                )

                batch_index = torch.tensor(
                    float(frame_idx), device=device, dtype=dtype
                )
                rois.append(torch.stack([batch_index, x1, y1, x2, y2]))

        rois_tensor = torch.stack(rois, dim=0)

        region_patches = roi_align(
            fused_imgs,
            rois_tensor,
            output_size=self.roi_size,
            spatial_scale=1.0,
        )
        region_features = self.region_cnn(region_patches)
        return region_features.flatten(start_dim=1)

    def forward(
        self,
        images: torch.Tensor,
        landmarks: torch.Tensor,
        flows: torch.Tensor,
    ) -> torch.Tensor:

        if images.ndim != 5:
            raise ValueError(
                f"images must be [B,T,C,H,W], got shape {tuple(images.shape)}"
            )
        if landmarks.ndim != 4 or landmarks.size(2) != 68 or landmarks.size(3) != 2:
            raise ValueError(
                "landmarks must be [B,T,68,2], got shape "
                f"{tuple(landmarks.shape)}"
            )
        if flows.ndim != 5:
            raise ValueError(
                f"flows must be [B,T,C,H,W], got shape {tuple(flows.shape)}"
            )

        batch_size, image_time, image_channels, height, width = images.shape
        flow_batch, flow_time, flow_channels, flow_height, flow_width = flows.shape

        if batch_size != flow_batch or batch_size != landmarks.size(0):
            raise ValueError("images, landmarks and flows must have the same batch size.")
        if image_time < flow_time or landmarks.size(1) < flow_time:
            raise ValueError("images and landmarks must not be shorter in time than flows.")
        if (height, width) != (flow_height, flow_width):
            raise ValueError("images and flows must have the same spatial size.")
        if image_channels != self.c_img or flow_channels != self.c_flow:
            raise ValueError(
                f"Input channels do not match the model: images have {image_channels} channels, "
                f"flows have {flow_channels} channels, but the model was built with c_img={self.c_img} and "
                f"c_flow={self.c_flow}. Make sure "
                "MicroExpressionModel(c_img=..., c_flow=...) matches the data."
            )


        images = images[:, -flow_time:]
        landmarks = landmarks[:, -flow_time:]

        num_graphs = batch_size * flow_time


        fused_imgs = torch.cat([images, flows], dim=2).reshape(
            num_graphs, image_channels + flow_channels, height, width
        )


        global_features = self.global_cnn(fused_imgs).flatten(start_dim=1)


        landmarks_flat = landmarks.reshape(num_graphs, 68, 2)
        landmark_features = self._sample_landmark_features(
            fused_imgs, landmarks_flat
        )


        region_features = self._extract_region_features(
            fused_imgs,
            landmarks_flat,
            image_height=height,
            image_width=width,
        )
        region_features = region_features.reshape(
            num_graphs * 7, self.region_dim
        )


        x_dict = {
            "landmark": landmark_features,
            "region": region_features,
            "global": global_features,
        }
        edge_index_dict = self._build_batched_edge_index_dict(num_graphs)


        edge_pair_dict = {
            ("landmark", "semantic", "landmark"): self.lmk_sem_pairs,
        }


        out_dict = x_dict
        edge_weight_dict: Optional[Dict[EdgeType, torch.Tensor]] = None
        for hetero_layer in self.hetero_layers:
            out_dict, edge_weight_dict = hetero_layer(
                out_dict,
                edge_index_dict,
                prev_edge_weight_dict=edge_weight_dict,
                num_graphs=num_graphs,
                edge_pair_dict=edge_pair_dict,
            )


        out_landmark = out_dict["landmark"].reshape(
            num_graphs, 68, self.hidden_dim
        )
        out_region = out_dict["region"].reshape(
            num_graphs, 7, self.hidden_dim
        )
        out_global = out_dict["global"].reshape(
            num_graphs, self.hidden_dim
        )


        pooled_landmark = out_landmark.mean(dim=1)
        pooled_region = out_region.mean(dim=1)

        fused_features = torch.cat(
            [pooled_landmark, pooled_region, out_global], dim=1
        )
        fused_features = fused_features.reshape(
            batch_size, flow_time, self.fused_dim
        )


        _, (hidden_state, _) = self.lstm(fused_features)
        final_hidden = torch.cat(
            [hidden_state[-2], hidden_state[-1]], dim=1
        )


        logits = self.classifier(final_hidden)
        return logits


if __name__ == "__main__":

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = MicroExpressionModel(
        num_classes=3,
        sequence_length=4,
        c_img=3,
        c_flow=2,
    ).to(device)

    assert hasattr(model.hetero_layers[0], "node_proj")
    assert all(not hasattr(layer, "node_proj") for layer in model.hetero_layers[1:])
    print("Input projection only in layer 1 (as in the paper): OK")

    batch_size, time_steps, height, width = 2, 4, 64, 64
    images = torch.randn(batch_size, time_steps, 3, height, width, device=device)
    flows = torch.randn(batch_size, time_steps, 2, height, width, device=device)


    landmarks = torch.rand(batch_size, time_steps, 68, 2, device=device) * 0.8 + 0.1

    logits = model(images, landmarks, flows)
    print("Logits shape:", tuple(logits.shape))


    probe_size = 16
    probe = torch.randn(2, model.landmark_dim, probe_size, probe_size, device=device)
    probe_x = torch.randint(0, probe_size, (2, 68), device=device)
    probe_y = torch.randint(0, probe_size, (2, 68), device=device)
    probe_landmarks = torch.stack(
        [(probe_x + 0.5) / probe_size, (probe_y + 0.5) / probe_size], dim=-1
    )
    sampled = model._sample_landmark_features(probe, probe_landmarks)
    assert sampled.shape == (2 * 68, model.landmark_dim)
    for frame_idx in range(2):
        expected = probe[frame_idx][:, probe_y[frame_idx], probe_x[frame_idx]].t()
        assert torch.allclose(
            sampled[frame_idx * 68:(frame_idx + 1) * 68], expected, atol=1e-4
        )
    print("Landmark point sampling (RGB + flow at the keypoint): OK")

    pairs = model.lmk_sem_pairs
    num_pairs, num_edges = pairs.size(1), model.base_lmk_sem.size(1)
    num_graphs = 3
    pair_values = torch.rand(num_graphs, num_pairs, device=device)
    candidate = torch.zeros(num_graphs, num_edges, device=device)
    candidate[:, pairs[0]] = pair_values
    candidate[:, pairs[1]] = pair_values
    expected_pairs = math.ceil(model.edge_keep_ratio * num_pairs - 1e-8)
    assert len(model.hetero_layers) == 3
    for layer in model.hetero_layers:
        keep = layer._select_edges(
            candidate.reshape(-1), pairs, num_graphs
        ).reshape(num_graphs, num_edges)
        assert (keep.sum(dim=1) == 2 * expected_pairs).all()
        assert (keep[:, pairs[0]] == keep[:, pairs[1]]).all()
        kept_pairs = keep[:, pairs[0]]
        for graph_idx in range(num_graphs):
            kept = pair_values[graph_idx][kept_pairs[graph_idx]]
            dropped = pair_values[graph_idx][~kept_pairs[graph_idx]]
            assert kept.min() >= dropped.max()
    print(
        f"Edge selection (all {len(model.hetero_layers)} layers): "
        f"keep {expected_pairs}/{num_pairs} edges per frame, OK"
    )

    loss = logits.sum()
    loss.backward()
    print("Backward pass: OK")