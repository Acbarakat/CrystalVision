-- Vincent (Gunslinger): When Vincent attacks or blocks, you may pay 《2》. If
-- you don't pay 《2》, Vincent breaks after the attack or the block and
-- doesn't deal any damage (it is broken as this auto-ability resolves).
-- When Vincent attacks or blocks, choose 1 Forward. Deal it 4000 damage.
local function pay_or_break(ctx)
    if ctx:may_pay({ "any", "any" }) then return end
    local vincent = ctx:source()
    if vincent and vincent:is_on_field() then vincent:destroy() end
end

local function shoot(ctx)
    local target = ctx:choose_target({ kind = "Forward" })
    if target then target:deal_damage(4000) end
end

return {
    on_attack = pay_or_break,
    on_block = pay_or_break,
    on_attack_2 = shoot,
    on_block_2 = shoot,
}
