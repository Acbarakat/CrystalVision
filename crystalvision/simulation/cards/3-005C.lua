-- Imaginary Brawler (3-005C): When Imaginary Brawler attacks, choose 1
-- Forward of the highest cost opponent controls. It cannot block this turn.
return {
    on_attack = function(ctx)
        local highest = nil
        for _, forward in ipairs(ctx:all_matching({ kind = "Forward", scope = "opponent" })) do
            if highest == nil or forward:cost() > highest then highest = forward:cost() end
        end
        if highest == nil then return end
        local target = ctx:choose_target({ kind = "Forward", scope = "opponent", min_cost = highest })
        if target then target:grant_keyword("Cannot Block") end
    end,
}
