-- Qator Bashtar (3-027R): EX BURST When Qator Bashtar attacks, choose 1
-- Forward of cost 3 or less opponent controls. Freeze it.
local function freeze_small(ctx)
    local target = ctx:choose_target({ kind = "Forward", scope = "opponent", max_cost = 3 })
    if target then target:freeze() end
end
return { on_attack = freeze_small, on_ex_burst = freeze_small }
