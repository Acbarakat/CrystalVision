-- Llednar (4-024R): When Llednar blocks or is blocked, if your opponent
-- doesn't pay 《2》, Llednar cannot be broken this turn.
-- When Llednar is chosen by a Summon or an ability of your opponent, if your
-- opponent doesn't pay 《2》, Llednar cannot be broken this turn.
local function unless_paid(ctx)
    if not ctx:may_pay({ "any", "any" }, "opponent") then ctx:source():prevent_break() end
end

return {
    on_block = unless_paid,
    on_blocked = unless_paid,
    on_chosen_by_opponent = unless_paid,
}
