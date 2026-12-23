-- Cid Aulstyne (3-036H): EX BURST When Cid Aulstyne enters the field, choose
-- 1 Forward opponent controls. If your opponent has no cards in his/her
-- hand, break it.
local function cid(ctx)
    local target = ctx:choose_target({ kind = "Forward", scope = "opponent" })
    if target and ctx:hand_count("opponent") == 0 then target:destroy() end
end
return { on_enter = cid, on_ex_burst = cid }
